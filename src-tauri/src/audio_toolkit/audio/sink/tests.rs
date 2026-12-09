use super::{AudioFrameCallback, CaptureSink, CaptureVad, GateVerdict, LevelCallback, VadPolicy};
use crate::audio_toolkit::vad::{VadFrame, VoiceActivityDetector};
use handy_recorder::{AudioChunk, Sink};
use std::sync::{mpsc, Arc, Mutex};

/// Keeps frames whose first sample is non-zero, and records how the sink
/// configured it.
#[derive(Default)]
struct ScriptedVad {
    frame_samples: usize,
    hangover: Arc<Mutex<Option<usize>>>,
    resets: Arc<Mutex<usize>>,
}

impl VoiceActivityDetector for ScriptedVad {
    fn push_frame<'a>(&'a mut self, frame: &'a [f32]) -> anyhow::Result<VadFrame<'a>> {
        Ok(if frame[0] != 0.0 {
            VadFrame::Speech(frame)
        } else {
            VadFrame::Noise
        })
    }

    fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    fn set_hangover_frames(&mut self, frames: usize) {
        *self.hangover.lock().unwrap() = Some(frames);
    }

    fn reset(&mut self) {
        *self.resets.lock().unwrap() += 1;
    }
}

const FRAME: usize = 4;

struct Harness {
    sink: CaptureSink,
    ready: mpsc::Receiver<()>,
    fed: Arc<Mutex<Vec<f32>>>,
    hangover: Arc<Mutex<Option<usize>>>,
    resets: Arc<Mutex<usize>>,
}

fn harness(policy: VadPolicy) -> Harness {
    let vad = ScriptedVad {
        frame_samples: FRAME,
        ..Default::default()
    };
    let hangover = Arc::clone(&vad.hangover);
    let resets = Arc::clone(&vad.resets);
    let fed = Arc::new(Mutex::new(Vec::new()));
    let on_audio: AudioFrameCallback = {
        let fed = Arc::clone(&fed);
        Arc::new(move |frame: &[f32]| fed.lock().unwrap().extend_from_slice(frame))
    };
    let on_levels: LevelCallback = Arc::new(|_| {});
    let (ready_tx, ready) = mpsc::channel();
    let sink = CaptureSink::new(
        CaptureVad::new(Box::new(vad), 10, 20),
        policy,
        on_levels,
        on_audio,
        ready_tx,
    );
    Harness {
        sink,
        ready,
        fed,
        hangover,
        resets,
    }
}

fn chunk(samples: &[f32], valid_frames: usize) -> AudioChunk<'_> {
    AudioChunk {
        samples,
        sample_rate: 16_000,
        channels: 1,
        valid_frames,
    }
}

#[test]
fn readiness_fires_once_on_the_first_chunk() {
    let mut h = harness(VadPolicy::Disabled);
    assert!(h.ready.try_recv().is_err());

    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));

    assert!(h.ready.try_recv().is_ok());
    // The sender is gone after the first chunk, so a second signal can't come.
    assert_eq!(h.ready.try_recv(), Err(mpsc::TryRecvError::Disconnected));
}

#[test]
fn readiness_waiter_wakes_when_a_recording_ends_without_audio() {
    let h = harness(VadPolicy::Offline);
    let _ = h.sink.finish();
    assert!(h.ready.recv().is_err());
}

#[test]
fn disabled_vad_keeps_every_real_sample_and_drops_padding() {
    let mut h = harness(VadPolicy::Disabled);
    h.sink.process_chunk(chunk(&[1.0, 0.0, 2.0, 0.0], FRAME));
    // Final chunk: one real frame, three of zero padding.
    h.sink.process_chunk(chunk(&[3.0, 0.0, 0.0, 0.0], 1));

    let expected = vec![1.0, 0.0, 2.0, 0.0, 3.0];
    assert_eq!(*h.fed.lock().unwrap(), expected);
    assert_eq!(h.sink.finish().samples, expected);
    assert_eq!(
        *h.resets.lock().unwrap(),
        0,
        "a disabled policy leaves VAD alone"
    );
}

#[test]
fn disabled_vad_reports_ungated_with_no_gate_numbers() {
    let mut h = harness(VadPolicy::Disabled);
    for _ in 0..8 {
        h.sink.process_chunk(chunk(&[0.5; FRAME], FRAME));
    }
    let captured = h.sink.finish();
    assert!(captured.ungated.is_none());
    let report = captured.report;
    assert_eq!(report.verdict, GateVerdict::Ungated);
    assert!(!report.vad_enabled);
    assert_eq!(report.sent_ms, 2);
    assert_eq!(report.duration_ms, 2);
    assert_eq!(report.frames, None);
    assert_eq!(report.floor_db, None);
    assert_eq!(report.gain_db, 0.0);
}

#[test]
fn a_recording_of_only_zeros_is_silent_input() {
    let mut h = harness(VadPolicy::Offline);
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    assert!(h.sink.finish().input_silent);
}

#[test]
fn a_recording_stopped_before_any_audio_is_not_silent_input() {
    // A quick tap that ends before the device delivers its first chunk says
    // nothing about the microphone.
    let h = harness(VadPolicy::Offline);
    assert!(!h.sink.finish().input_silent);
}

#[test]
fn sound_counts_even_when_vad_drops_it() {
    let mut h = harness(VadPolicy::Offline);
    // Noise to the detector (its first sample is zero), but not silence.
    h.sink.process_chunk(chunk(&[0.0, 0.01, 0.0, 0.0], FRAME));
    let captured = h.sink.finish();
    assert!(captured.samples.is_empty());
    assert!(!captured.input_silent);
}

#[test]
fn vad_trims_only_the_ends_and_keeps_the_pause_between_speech() {
    let mut h = harness(VadPolicy::Offline);
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[1e-6; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[2e-6; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));

    // Values too small for the energy detector: Silero alone decides.
    // The pause is fed live once speech resumes; the trailing frame never is.
    let expected = [[1e-6; FRAME], [0.0; FRAME], [2e-6; FRAME]].concat();
    assert_eq!(*h.fed.lock().unwrap(), expected);
    let captured = h.sink.finish();
    assert_eq!(captured.samples, expected);
    assert_eq!(captured.gain, 1.0);
    // The whole recording is kept for saving.
    assert_eq!(
        captured.ungated.unwrap(),
        [
            [0.0; FRAME],
            [1e-6; FRAME],
            [0.0; FRAME],
            [2e-6; FRAME],
            [0.0; FRAME]
        ]
        .concat()
    );
}

#[test]
fn each_recording_resets_the_detector_with_its_policys_hangover() {
    let offline = harness(VadPolicy::Offline);
    assert_eq!(*offline.hangover.lock().unwrap(), Some(10));
    assert_eq!(*offline.resets.lock().unwrap(), 1);

    let streaming = harness(VadPolicy::Streaming);
    assert_eq!(*streaming.hangover.lock().unwrap(), Some(20));
    assert_eq!(*streaming.resets.lock().unwrap(), 1);
}

#[test]
fn finish_returns_the_detector_for_the_next_recording() {
    let h = harness(VadPolicy::Offline);
    let captured = h.sink.finish();
    assert_eq!(captured.vad.frame_samples(), FRAME);
    assert_eq!(captured.vad.hangover_for(VadPolicy::Streaming), 20);
}

/// The real gate: Silero with Handy's smoothing, the energy detector, and
/// a whispered clip (`say -v Whisper`, 16 kHz mono) in hiss, as a
/// recording made with the key held.
mod whisper_fixture {
    use super::super::gate::{GateTiming, SpeechGate, UNGATED_CAP_SAMPLES};
    use super::super::{
        AudioFrameCallback, CaptureSink, CaptureVad, CapturedAudio, GateVerdict, LevelCallback,
        VadPolicy,
    };
    use crate::audio_toolkit::vad::{
        frames_for_duration_ms, SileroVad, SmoothedVad, VadFrame, VoiceActivityDetector,
        VAD_OFFLINE_HANGOVER_MS, VAD_ONSET_MS, VAD_PREFILL_MS, VAD_STREAMING_HANGOVER_MS,
    };
    use handy_recorder::{AudioChunk, Sink};
    use std::path::Path;
    use std::sync::{mpsc, Arc, Mutex};

    const MODEL: &str = "resources/models/silero-vad-v6.2-F32.gguf";
    const CLIP: &str = "tests/fixtures/whisper_send_it_to_jev_tonight.wav";

    fn root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    /// Silero as a recording uses it. The model is in the repository; a
    /// checkout without it fails here rather than passing without testing.
    fn smoothed_silero() -> SmoothedVad {
        let silero = SileroVad::new(root().join(MODEL), 0.3)
            .unwrap_or_else(|e| panic!("Silero model {MODEL} is needed: {e}"));
        let frame = silero.frame_samples();
        SmoothedVad::new(
            Box::new(silero),
            frames_for_duration_ms(VAD_PREFILL_MS, frame),
            frames_for_duration_ms(VAD_OFFLINE_HANGOVER_MS, frame),
            frames_for_duration_ms(VAD_ONSET_MS, frame),
        )
    }

    fn noise(len: usize, rms: f32, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).max(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                ((state as f32 / u32::MAX as f32) * 2.0 - 1.0) * rms * 3f32.sqrt()
            })
            .collect()
    }

    fn db(x: f32) -> f32 {
        10f32.powf(x / 20.0)
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    /// 1 s of hiss at -70 dBFS, the clip at `level` dBFS RMS (`None`: as
    /// recorded), 1 s of hiss; hiss under the clip too.
    fn recording(level: Option<f32>) -> Vec<f32> {
        let clip = crate::audio_toolkit::read_wav_samples(root().join(CLIP)).unwrap();
        let gain = level.map_or(1.0, |l| db(l) / rms(&clip));
        let mut pcm = vec![0.0; 16_000];
        pcm.extend(clip.iter().map(|s| s * gain));
        pcm.extend(vec![0.0; 16_000]);
        let hiss = noise(pcm.len(), db(-70.0), 11);
        pcm.iter().zip(hiss).map(|(s, h)| s + h).collect()
    }

    /// What the gate before this change kept: Silero's smoothing alone.
    fn old_gate_kept(pcm: &[f32]) -> usize {
        let mut vad = smoothed_silero();
        let frame = vad.frame_samples();
        pcm.chunks(frame)
            .map(|c| {
                let mut f = c.to_vec();
                f.resize(frame, 0.0);
                match vad.push_frame(&f).unwrap() {
                    crate::audio_toolkit::vad::VadFrame::Speech(s) => s.len(),
                    _ => 0,
                }
            })
            .sum()
    }

    /// Runs `pcm` through a real sink; returns (samples for the model, fed
    /// live, gain, ungated).
    fn through_sink(pcm: &[f32]) -> (Vec<f32>, Vec<f32>, f32, Option<Vec<f32>>) {
        let (captured, fed) = capture(pcm);
        (captured.samples, fed, captured.gain, captured.ungated)
    }

    /// Runs `pcm` through a real sink; returns what it hands back and what
    /// it fed live.
    fn capture(pcm: &[f32]) -> (CapturedAudio, Vec<f32>) {
        let smoothed = smoothed_silero();
        let frame = smoothed.frame_samples();
        let fed = Arc::new(Mutex::new(Vec::new()));
        let on_audio: AudioFrameCallback = {
            let fed = Arc::clone(&fed);
            Arc::new(move |f: &[f32]| fed.lock().unwrap().extend_from_slice(f))
        };
        let on_levels: LevelCallback = Arc::new(|_| {});
        let (ready, _rx) = mpsc::channel();
        let mut sink = CaptureSink::new(
            CaptureVad::new(
                Box::new(smoothed),
                frames_for_duration_ms(VAD_OFFLINE_HANGOVER_MS, frame),
                frames_for_duration_ms(VAD_STREAMING_HANGOVER_MS, frame),
            ),
            VadPolicy::Offline,
            on_levels,
            on_audio,
            ready,
        );
        for c in pcm.chunks(frame) {
            let mut f = c.to_vec();
            f.resize(frame, 0.0);
            sink.process_chunk(AudioChunk {
                samples: &f,
                sample_rate: 16_000,
                channels: 1,
                valid_frames: c.len(),
            });
        }
        let captured = sink.finish();
        let fed = fed.lock().unwrap().clone();
        (captured, fed)
    }

    #[test]
    fn a_whispered_dictation_reaches_the_model_and_is_kept_whole() {
        let clip_len = crate::audio_toolkit::read_wav_samples(root().join(CLIP))
            .unwrap()
            .len();
        let clip_start = 16_000;
        // At -60 dBFS (10 dB over the hiss) this clip is too faint for both
        // detectors; the old gate dropped it too.
        for level in [None, Some(-40.0), Some(-50.0)] {
            let pcm = recording(level);
            let (samples, fed, gain, ungated) = through_sink(&pcm);
            assert!(samples.len() < pcm.len(), "{level:?}: nothing trimmed");
            // The live feed is the model's audio before gain, and it holds
            // the whole clip, its first sample included.
            assert_eq!(fed.len(), samples.len(), "{level:?}");
            let clip = &pcm[clip_start..clip_start + clip_len];
            assert!(
                fed.windows(clip_len).any(|w| w == clip),
                "{level:?}: the clip is not whole in what was sent"
            );
            if gain == 1.0 {
                assert_eq!(fed, samples, "{level:?}");
            }
            assert_eq!(ungated.as_deref(), Some(&pcm[..]), "{level:?}");
        }
    }

    #[test]
    fn silence_and_steady_low_noise_still_produce_nothing() {
        for pcm in [vec![0.0; 32_000], noise(32_000, db(-60.0), 5)] {
            let (samples, fed, gain, _) = through_sink(&pcm);
            assert!(samples.is_empty());
            assert!(fed.is_empty());
            assert_eq!(gain, 1.0);
        }
    }

    #[test]
    fn a_no_speech_recording_hands_back_its_ungated_audio_and_report() {
        // 2 s of room noise: no speech, but kept whole for saving.
        let pcm = noise(32_000, db(-60.0), 5);
        let (captured, _) = capture(&pcm);
        assert!(captured.samples.is_empty());
        assert_eq!(captured.ungated.as_deref(), Some(&pcm[..]));
        let report = captured.report;
        assert_eq!(report.verdict, GateVerdict::NoSpeech);
        assert_eq!(report.duration_ms, 2_000);
        assert_eq!(report.sent_ms, 0);
        assert!(report.vad_enabled);
        assert_eq!(report.frames, Some(32_000usize.div_ceil(512)));
    }

    #[test]
    fn the_report_matches_what_the_gate_did_on_the_fixture() {
        for level in [None, Some(-50.0)] {
            let pcm = recording(level);
            let (captured, _) = capture(&pcm);
            let report = &captured.report;

            // The same gate, driven by hand.
            let mut vad = smoothed_silero();
            let frame = vad.frame_samples();
            let mut gate = SpeechGate::new(
                frame,
                16_000,
                GateTiming {
                    prefill_frames: frames_for_duration_ms(VAD_PREFILL_MS, frame),
                    hangover_frames: frames_for_duration_ms(VAD_OFFLINE_HANGOVER_MS, frame),
                    onset_frames: frames_for_duration_ms(VAD_ONSET_MS * 5 / 3, frame),
                },
                UNGATED_CAP_SAMPLES,
            );
            let mut sent = 0;
            for c in pcm.chunks(frame) {
                let mut f = c.to_vec();
                f.resize(frame, 0.0);
                let silero = match vad.push_frame(&f).unwrap() {
                    VadFrame::Speech(s) => Some(s.to_vec()),
                    VadFrame::Noise => None,
                };
                gate.push(c, silero.as_deref(), &mut |a| sent += a.len());
            }
            let result = gate.finish();
            let stats = result.stats;
            let ms = |samples: usize| (samples * 1000 / 16_000) as u64;

            assert_eq!(report.verdict, GateVerdict::Speech, "{level:?}");
            assert_eq!(report.duration_ms, ms(pcm.len()));
            assert_eq!(report.frames, Some(pcm.len().div_ceil(frame)));
            assert_eq!(report.frames, Some(stats.frames_in));
            assert_eq!(report.silero_kept_frames, Some(stats.silero_frames));
            assert_eq!(report.energy_active_frames, Some(stats.energy_frames));
            assert_eq!(
                report.longest_energy_run_ms,
                Some(ms(stats.longest_energy_run * frame))
            );
            assert_eq!(
                report.pauses_cut_ms,
                Some(ms(stats.pause_frames_cut * frame))
            );
            assert_eq!(report.floor_db, result.floor_db);
            assert_eq!(report.speech_level_db, result.speech_level_db);
            assert!(report.floor_db.is_some() && report.speech_level_db.is_some());
            assert_eq!(report.sent_ms, ms(sent));
            assert_eq!(report.sent_ms, ms(captured.samples.len()));
            assert_eq!(report.gain_db, 20.0 * captured.gain.log10());
            assert_eq!(report.silero_kept_nothing, stats.silero_frames == 0);
            assert_eq!(report.silero_kept_nothing, captured.silero_kept_nothing);
            assert!(report.vad_enabled);
            assert!(!report.overflowed_cap);
        }
    }

    /// Before and after table, and the gated clips for transcription:
    /// `WHISPER_GATE_OUT=<dir> cargo test --lib whisper_gate_report -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn whisper_gate_report() {
        let out = std::env::var_os("WHISPER_GATE_OUT").map(std::path::PathBuf::from);
        let clip = crate::audio_toolkit::read_wav_samples(root().join(CLIP)).unwrap();
        println!(
            "clip {} samples, {:.1} dBFS RMS",
            clip.len(),
            20.0 * rms(&clip).log10()
        );
        for level in [None, Some(-30.0), Some(-40.0), Some(-50.0), Some(-60.0)] {
            let pcm = recording(level);
            let old = old_gate_kept(&pcm);
            let (samples, _, gain, _) = through_sink(&pcm);
            println!(
                "level {:>5}: recording {} | old gate kept {} | new gate kept {} | gain {:.1} dB",
                level.map_or("as is".to_string(), |l| format!("{l}")),
                pcm.len(),
                old,
                samples.len(),
                20.0 * gain.log10()
            );
            if let Some(dir) = &out {
                let name = level.map_or("full".to_string(), |l| format!("{l}"));
                let plain: Vec<f32> = samples.iter().map(|s| s / gain).collect();
                crate::audio_toolkit::save_wav_file(dir.join(format!("gated_{name}.wav")), &plain)
                    .unwrap();
                crate::audio_toolkit::save_wav_file(
                    dir.join(format!("gated_{name}_gain.wav")),
                    &samples,
                )
                .unwrap();
            }
        }
    }

    /// Local check on real recordings that stay out of the repository:
    /// `WHISPER_REAL_DIR=<dir> cargo test --lib whisper_real_clips -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn whisper_real_clips() {
        let dir = std::path::PathBuf::from(std::env::var_os("WHISPER_REAL_DIR").unwrap());
        for name in ["old_attempt1.wav", "old_normal_voice.wav"] {
            let pcm = crate::audio_toolkit::read_wav_samples(dir.join(name)).unwrap();
            let smoothed = smoothed_silero();
            let frame = smoothed.frame_samples();
            let vad = CaptureVad::new(
                Box::new(smoothed),
                frames_for_duration_ms(VAD_OFFLINE_HANGOVER_MS, frame),
                frames_for_duration_ms(VAD_STREAMING_HANGOVER_MS, frame),
            );
            let captured = super::super::gate_recording(vad, VadPolicy::Offline, &pcm);
            println!(
                "{name}: {} samples in, old gate {}, {} sent, gain {:.1} dB, Silero kept nothing {}",
                pcm.len(),
                old_gate_kept(&pcm),
                captured.samples.len(),
                20.0 * captured.gain.log10(),
                captured.silero_kept_nothing
            );
        }
    }
}
