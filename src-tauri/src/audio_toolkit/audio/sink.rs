use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use handy_recorder::{AudioChunk, Sink};

use crate::audio_toolkit::{
    audio::AudioVisualiser,
    constants,
    vad::{frames_for_duration_ms, VadFrame, VoiceActivityDetector, VAD_ONSET_MS, VAD_PREFILL_MS},
};

use gate::{apply_quiet_gain, GateTiming, SpeechGate, UNGATED_CAP_SAMPLES};
pub use preroll::{Handoff, MicSink, PRE_ROLL_MS};
pub use report::{GateReport, GateVerdict};

/// How 16 kHz mono frames should be filtered for one recording session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VadPolicy {
    /// Bypass VAD and forward every frame.
    Disabled,
    /// Current offline-tuned VAD profile.
    Offline,
    /// VAD profile with a longer post-speech tail for streaming-capable models.
    Streaming,
}

/// A single VAD engine plus the two hangover-tail lengths its smoothing wrapper
/// should use. The offline and streaming policies are never active
/// concurrently, so one detector is reconfigured per recording rather than
/// kept as two resident engines.
pub struct CaptureVad {
    detector: Box<dyn VoiceActivityDetector>,
    offline_hangover_frames: usize,
    streaming_hangover_frames: usize,
}

impl CaptureVad {
    pub fn new(
        detector: Box<dyn VoiceActivityDetector>,
        offline_hangover_frames: usize,
        streaming_hangover_frames: usize,
    ) -> Self {
        assert!(
            detector.frame_samples() > 0,
            "VAD frame size must be non-zero"
        );
        Self {
            detector,
            offline_hangover_frames,
            streaming_hangover_frames,
        }
    }

    /// Samples per detector frame; the recorder delivers chunks of this size.
    pub fn frame_samples(&self) -> usize {
        self.detector.frame_samples()
    }

    /// Post-speech hangover tail (in detector frames) for the given policy.
    /// `Disabled` never reaches the detector, so it maps to the offline value.
    /// The energy detector's tail uses the same length.
    fn hangover_for(&self, policy: VadPolicy) -> usize {
        match policy {
            VadPolicy::Streaming => self.streaming_hangover_frames,
            VadPolicy::Offline | VadPolicy::Disabled => self.offline_hangover_frames,
        }
    }
}

/// Energy alone needs a longer run than Silero to count: about 100 ms of
/// consecutive active frames, so a tap on the desk or a keystroke does not.
fn energy_onset_frames(frame: usize) -> usize {
    frames_for_duration_ms(VAD_ONSET_MS * 5 / 3, frame)
}

/// Receives spectrum levels for the recording overlay.
pub type LevelCallback = Arc<dyn Fn(Vec<f32>) + Send + Sync + 'static>;
/// Receives each 16 kHz mono frame that passes the recording's VAD policy, in
/// order. Used to feed live streaming transcription as audio arrives.
pub type AudioFrameCallback = Arc<dyn Fn(&[f32]) + Send + Sync + 'static>;

/// What a finished recording hands back.
pub struct CapturedAudio {
    /// 16 kHz mono samples that passed the VAD policy: what the model gets.
    /// Gain is already applied (see `gain`).
    pub samples: Vec<f32>,
    /// The whole recording before gating and gain, when the gate ran and it
    /// fits the cap: what is saved. Also when the gate found no speech.
    pub ungated: Option<Vec<f32>>,
    /// Gain applied to `samples` to lift a quiet recording; 1.0 for none.
    /// Frames fed live went out before it, so a live decode of them no
    /// longer matches `samples` when this is not 1.0.
    pub gain: f32,
    /// The gate ran and Silero kept no frame: any speech was energy alone.
    pub silero_kept_nothing: bool,
    /// The gate's numbers for this recording.
    pub report: GateReport,
    /// Every sample received (pre-VAD) was exactly zero, e.g. a muted mic.
    /// False when no audio arrived at all.
    pub input_silent: bool,
    /// The detector the recording borrowed, for the next one.
    pub vad: CaptureVad,
}

/// One recording's consumer of 16 kHz mono audio from handy-recorder. Runs on
/// the recorder's delivery thread, never the real-time audio thread, so it
/// can run VAD inline. Chunks are exactly one VAD frame long.
pub struct CaptureSink {
    vad: CaptureVad,
    policy: VadPolicy,
    visualizer: AudioVisualiser,
    on_levels: LevelCallback,
    on_audio: AudioFrameCallback,
    /// Signalled on the first chunk: the device is delivering audio. Silence
    /// counts; readiness is not speech.
    ready: Option<mpsc::Sender<()>>,
    samples: Vec<f32>,
    heard_sound: bool,
    /// Present unless the policy is `Disabled`.
    gate: Option<SpeechGate>,
    /// Samples of always-on lead-in the recording began with.
    pre_roll_samples: usize,
    /// When the recording was requested, for how long its first audio took.
    pressed_at: Option<Instant>,
    mic_start: Option<Duration>,
}

/// Spectrum window at 16 kHz: 32 ms, near the overlay's ~30 Hz refresh.
const VISUALIZER_WINDOW: usize = 512;
const VISUALIZER_BUCKETS: usize = 16;

impl CaptureSink {
    /// A sink for one recording. Resets the detector and applies the policy's
    /// hangover tail, so no state carries over from the previous recording.
    pub fn new(
        mut vad: CaptureVad,
        policy: VadPolicy,
        on_levels: LevelCallback,
        on_audio: AudioFrameCallback,
        ready: mpsc::Sender<()>,
    ) -> Self {
        let gate = (policy != VadPolicy::Disabled).then(|| {
            let hangover = vad.hangover_for(policy);
            vad.detector.set_hangover_frames(hangover);
            vad.detector.reset();
            let frame = vad.frame_samples();
            SpeechGate::new(
                frame,
                constants::WHISPER_SAMPLE_RATE,
                GateTiming {
                    prefill_frames: frames_for_duration_ms(VAD_PREFILL_MS, frame),
                    hangover_frames: hangover,
                    onset_frames: energy_onset_frames(frame),
                },
                UNGATED_CAP_SAMPLES,
            )
        });
        Self {
            vad,
            policy,
            visualizer: AudioVisualiser::new(
                constants::WHISPER_SAMPLE_RATE,
                VISUALIZER_WINDOW,
                VISUALIZER_BUCKETS,
                400.0,
                4000.0,
            ),
            on_levels,
            on_audio,
            ready: Some(ready),
            samples: Vec::new(),
            heard_sound: false,
            gate,
            pre_roll_samples: 0,
            pressed_at: None,
            mic_start: None,
        }
    }

    /// Marks when the recording was requested (not the key edge), so the
    /// report says how long its first audio took.
    pub fn with_press(mut self, pressed_at: Instant) -> Self {
        self.pressed_at = Some(pressed_at);
        self
    }

    /// Samples per detector frame: the chunk size it takes.
    pub fn frame_samples(&self) -> usize {
        self.vad.frame_samples()
    }

    /// The detector, from a sink that never recorded (its start failed).
    pub fn into_vad(self) -> CaptureVad {
        self.vad
    }

    /// Hands back the recording and the detector. Logs what VAD still held
    /// back when the recording stopped, and what the gate kept.
    pub fn finish(mut self) -> CapturedAudio {
        // Diagnostic for audio still withheld when capture stopped; it is not
        // conclusive in either direction.
        if self.policy != VadPolicy::Disabled {
            if let Some(report) = self.vad.detector.tail_report() {
                log::debug!(
                    "VAD at stop: withheld tail {} frames (~{}ms, {} voiced), in_speech={}, onset_counter={}, hangover_counter={}",
                    report.withheld_frames,
                    report.withheld_frames * self.vad.frame_samples() * 1000
                        / constants::WHISPER_SAMPLE_RATE as usize,
                    report.withheld_voiced_frames,
                    report.in_speech,
                    report.onset_counter,
                    report.hangover_counter
                );
            }
        }
        let mut ungated = None;
        let mut gain = 1.0;
        let mut report = match self.gate.take() {
            Some(gate) => {
                let mut result = gate.finish();
                if !result.speech {
                    // No speech: nothing for the model, as before. The
                    // ungated recording still comes back, to be kept.
                    self.samples.clear();
                } else {
                    gain = apply_quiet_gain(&mut self.samples, result.speech_level_db);
                }
                ungated = result.ungated.take();
                GateReport::gated(&result, self.vad.frame_samples(), self.samples.len(), gain)
            }
            None => GateReport::ungated(self.samples.len()),
        };
        report.pre_roll_ms = report::samples_ms(self.pre_roll_samples);
        report.mic_start_ms = self.mic_start.map(|d| d.as_millis() as u64);
        if report.vad_enabled {
            report.log();
        }
        CapturedAudio {
            samples: self.samples,
            ungated,
            gain,
            silero_kept_nothing: report.silero_kept_nothing,
            report,
            // `ready` is spent on the first chunk, so `None` means audio came.
            input_silent: self.ready.is_none() && !self.heard_sound,
            vad: self.vad,
        }
    }

    fn emit(samples: &mut Vec<f32>, on_audio: &AudioFrameCallback, frame: &[f32]) {
        samples.extend_from_slice(frame);
        on_audio(frame);
    }
}

impl Sink for CaptureSink {
    fn process_chunk(&mut self, chunk: AudioChunk<'_>) {
        if let Some(ready) = self.ready.take() {
            self.mic_start = self.pressed_at.map(|at| at.elapsed());
            let _ = ready.send(());
        }
        if !self.heard_sound && !chunk.is_digital_silence() {
            self.heard_sound = true;
        }

        // Mono by construction: the recorder mixes down or picks one channel.
        let real = &chunk.samples[..chunk.valid_frames];
        if let Some(levels) = self.visualizer.feed(real) {
            (self.on_levels)(levels);
        }

        let Some(gate) = self.gate.as_mut() else {
            Self::emit(&mut self.samples, &self.on_audio, real);
            return;
        };

        // The detector needs whole frames, so the final chunk goes in with its
        // zero padding; the gate passes on only real samples (past the
        // ungated cap, Silero's release as is: at most one frame of padding).
        let silero = match self
            .vad
            .detector
            .push_frame(chunk.samples)
            .unwrap_or(VadFrame::Speech(chunk.samples))
        {
            VadFrame::Speech(frame) => Some(frame),
            VadFrame::Noise => None,
        };
        let (samples, on_audio) = (&mut self.samples, &self.on_audio);
        gate.push(real, silero, &mut |audio| {
            Self::emit(samples, on_audio, audio)
        });
    }
}

/// Runs a whole recording through a recording's gate and gain, as if it had
/// been captured live with `policy`: what a retry or an evaluation of a
/// saved recording uses, so it hears what the first run heard.
pub fn gate_recording(vad: CaptureVad, policy: VadPolicy, pcm: &[f32]) -> CapturedAudio {
    let frame = vad.frame_samples();
    let (ready, _ready_rx) = mpsc::channel();
    let mut sink = CaptureSink::new(vad, policy, Arc::new(|_| {}), Arc::new(|_| {}), ready);
    let mut padded = vec![0.0; frame];
    for chunk in pcm.chunks(frame) {
        padded[..chunk.len()].copy_from_slice(chunk);
        padded[chunk.len()..].fill(0.0);
        sink.process_chunk(AudioChunk {
            samples: &padded,
            sample_rate: constants::WHISPER_SAMPLE_RATE,
            channels: 1,
            valid_frames: chunk.len(),
        });
    }
    sink.finish()
}

mod gate;
mod preroll;
mod report;

#[cfg(test)]
mod tests;
