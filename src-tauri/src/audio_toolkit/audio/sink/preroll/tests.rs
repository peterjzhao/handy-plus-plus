use super::*;
use crate::audio_toolkit::audio::sink::{
    AudioFrameCallback, CaptureVad, GateReport, GateVerdict, LevelCallback, VadPolicy,
};
use crate::audio_toolkit::vad::{
    frames_for_duration_ms, SileroVad, SmoothedVad, VadFrame, VAD_OFFLINE_HANGOVER_MS,
    VAD_ONSET_MS, VAD_PREFILL_MS, VAD_STREAMING_HANGOVER_MS,
};
use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;

const FRAME: usize = 512;
/// Frames in a full ring, counted back from the press, and the partial
/// frame's samples at its oldest end.
const N: usize = PRE_ROLL_SAMPLES / FRAME;
const HEAD: usize = PRE_ROLL_SAMPLES - N * FRAME;
const LEAD: usize = ONSET_LEAD_MS * 16;

/// A detector with a fixed verdict on every frame.
struct Fixed(bool);

impl VoiceActivityDetector for Fixed {
    fn push_frame<'a>(&'a mut self, frame: &'a [f32]) -> anyhow::Result<VadFrame<'a>> {
        Ok(if self.0 {
            VadFrame::Speech(frame)
        } else {
            VadFrame::Noise
        })
    }

    fn frame_samples(&self) -> usize {
        FRAME
    }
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

fn chunk(samples: &[f32], valid_frames: usize) -> AudioChunk<'_> {
    AudioChunk {
        samples,
        sample_rate: 16_000,
        channels: 1,
        valid_frames,
    }
}

/// Feeds `pcm` as the recorder would: whole chunks, the last one padded.
fn feed(sink: &mut dyn Sink, pcm: &[f32], frame: usize) {
    for c in pcm.chunks(frame) {
        let mut f = c.to_vec();
        f.resize(frame, 0.0);
        sink.process_chunk(chunk(&f, c.len()));
    }
}

/// Hands `capture` over, pressed now; the standby must be live.
fn give(handoff: &Handoff, capture: CaptureSink) {
    assert!(
        handoff.hand_over(capture, Instant::now()).is_none(),
        "the standby is live"
    );
}

fn capture_sink(
    detector: Box<dyn VoiceActivityDetector>,
    policy: VadPolicy,
) -> (CaptureSink, Arc<Mutex<Vec<f32>>>) {
    let frame = detector.frame_samples();
    let fed = Arc::new(Mutex::new(Vec::new()));
    let on_audio: AudioFrameCallback = {
        let fed = Arc::clone(&fed);
        Arc::new(move |f: &[f32]| fed.lock().unwrap().extend_from_slice(f))
    };
    let on_levels: LevelCallback = Arc::new(|_| {});
    let (ready, _) = mpsc::channel();
    let sink = CaptureSink::new(
        CaptureVad::new(
            detector,
            frames_for_duration_ms(VAD_OFFLINE_HANGOVER_MS, frame),
            frames_for_duration_ms(VAD_STREAMING_HANGOVER_MS, frame),
        ),
        policy,
        on_levels,
        on_audio,
        ready,
    );
    (sink, fed)
}

/* ---------- the ring ---------------------------------------------------- */

#[test]
fn the_ring_keeps_the_last_second_in_order() {
    let mut ring = PreRollRing::new(PRE_ROLL_SAMPLES);
    let counting: Vec<f32> = (0..40_000).map(|i| i as f32).collect();
    for c in counting.chunks(FRAME) {
        ring.push(c);
    }
    assert_eq!(ring.len(), PRE_ROLL_SAMPLES);
    assert_eq!(ring.take(), counting[40_000 - PRE_ROLL_SAMPLES..]);
    assert_eq!(ring.len(), 0, "taking empties it");
}

#[test]
fn the_ring_overwrites_its_oldest_samples_first() {
    let mut ring = PreRollRing::new(10);
    ring.push(&[1.0, 2.0, 3.0]);
    assert_eq!(ring.len(), 3);
    // More than it holds at once: only the newest fit.
    ring.push(&(10..30).map(|i| i as f32).collect::<Vec<_>>());
    ring.push(&[30.0, 31.0]);
    assert_eq!(ring.take(), (22..32).map(|i| i as f32).collect::<Vec<_>>());
}

#[test]
fn a_standby_sink_starts_empty_and_its_ring_goes_with_the_handoff() {
    let handoff = Handoff::default();
    let mut standby = MicSink::standby(handoff.clone());
    assert_eq!(standby.standby.as_ref().unwrap().ring.len(), 0);
    feed(&mut standby, &vec![0.1; FRAME * 4], FRAME);
    assert_eq!(standby.standby.as_ref().unwrap().ring.len(), FRAME * 4);

    let (capture, _) = capture_sink(Box::new(Fixed(true)), VadPolicy::Disabled);
    give(&handoff, capture);
    feed(&mut standby, &vec![0.2; FRAME], FRAME);
    assert!(
        standby.standby.is_none(),
        "the ring is dropped at the handoff"
    );
    assert!(lock(&handoff.state).capture.is_none());
}

/* ---------- the decision ------------------------------------------------ */

/// Speech in frames `runs` (`(from, to)`, counted from the oldest whole
/// frame) of a full ring; returns the lead-in.
fn decide(runs: &[(usize, usize)]) -> usize {
    let speech: Vec<bool> = (0..N)
        .map(|k| runs.iter().any(|&(from, to)| (from..to).contains(&k)))
        .collect();
    lead_in_from_frames(&speech, FRAME, HEAD, PRE_ROLL_SAMPLES, 0)
}

fn from_frame(start: usize) -> usize {
    PRE_ROLL_SAMPLES - (HEAD + start * FRAME - LEAD)
}

#[test]
fn voice_still_going_at_the_press_is_attached_from_its_onset_plus_the_lead() {
    assert_eq!(decide(&[(20, N)]), from_frame(20));
    // A short pause in it (5 frames, 160 ms) is bridged.
    assert_eq!(decide(&[(14, 20), (25, N)]), from_frame(14));
    // The voice stopped 250 ms before the press: still going.
    assert_eq!(decide(&[(15, N - 8)]), from_frame(15));
}

#[test]
fn silence_at_the_press_attaches_nothing() {
    assert_eq!(decide(&[]), 0);
}

#[test]
fn voice_that_ended_500_ms_before_the_press_attaches_nothing() {
    // The last speech frame ends 16 frames (512 ms) before the press.
    assert_eq!(decide(&[(5, N - 16)]), 0);
    // Just past the window: 10 frames is 320 ms.
    assert_eq!(decide(&[(5, N - 10)]), 0);
}

#[test]
fn an_earlier_voice_400_ms_before_a_new_one_is_left_out() {
    // 13 silent frames (416 ms) between the two.
    assert_eq!(decide(&[(2, 10), (23, N)]), from_frame(23));
}

#[test]
fn a_voice_longer_than_the_ring_is_capped_at_one_second() {
    assert_eq!(decide(&[(0, N)]), PRE_ROLL_SAMPLES);
    assert_eq!(PRE_ROLL_SAMPLES * 1000 / 16_000, 1_000);
    // A voice reaching the oldest frames: the lead is clipped by the ring.
    assert_eq!(decide(&[(1, N)]), PRE_ROLL_SAMPLES);
}

#[test]
fn a_whisper_only_the_energy_detector_hears_is_attached() {
    // Room hiss, then a whisper 25 dB above it from frame 19 to the press;
    // Silero hears nothing.
    let mut ring = noise(HEAD + 19 * FRAME, db(-70.0), 1);
    ring.extend(noise(12 * FRAME, db(-45.0), 2));
    assert_eq!(ring.len(), PRE_ROLL_SAMPLES);
    assert_eq!(lead_in_samples(&mut Fixed(false), &ring, 0), from_frame(19));
}

#[test]
fn steady_noise_alone_attaches_nothing() {
    for level in [-70.0, -50.0, -30.0] {
        let ring = noise(PRE_ROLL_SAMPLES, db(level), 3);
        assert_eq!(
            lead_in_samples(&mut Fixed(false), &ring, 0),
            0,
            "{level} dBFS"
        );
    }
    // Digital silence neither.
    assert_eq!(
        lead_in_samples(&mut Fixed(false), &vec![0.0; PRE_ROLL_SAMPLES], 0),
        0
    );
}

#[test]
fn a_short_ring_attaches_at_most_what_it_holds() {
    // Just after a recording stopped: four frames (128 ms), all voice.
    assert_eq!(
        lead_in_samples(&mut Fixed(true), &vec![0.1; 4 * FRAME], 0),
        4 * FRAME
    );
    // Three frames (96 ms) is not enough voice.
    assert_eq!(
        lead_in_samples(&mut Fixed(true), &vec![0.1; 3 * FRAME], 0),
        0
    );
    assert_eq!(
        lead_in_samples(&mut Fixed(true), &vec![0.1; FRAME - 1], 0),
        0
    );
    assert_eq!(lead_in_samples(&mut Fixed(true), &[], 0), 0);
}

/* ---------- continuity -------------------------------------------------- */

/// A counting signal through standby and a handed-in recording: everything
/// from where the lead-in starts comes out once, in order.
fn split_counting(standby_chunks: usize, live_samples: usize, policy: VadPolicy) {
    let total = standby_chunks * FRAME + live_samples;
    // Never zero, so the gate's energy detector never sees digital silence.
    let counting: Vec<f32> = (0..total).map(|i| (i + 1) as f32 * 1e-5).collect();
    let (before, after) = counting.split_at(standby_chunks * FRAME);

    let handoff = Handoff::default();
    let mut sink = MicSink::standby(handoff.clone());
    feed(&mut sink, before, FRAME);
    let (capture, fed) = capture_sink(Box::new(Fixed(true)), policy);
    give(&handoff, capture.with_press(Instant::now()));
    feed(&mut sink, after, FRAME);
    let captured = sink.finish().expect("a recording was handed in");

    // Every frame is voice, so the lead-in is the whole ring, given the
    // 100 ms of voice it needs.
    let lead = before.len().min(PRE_ROLL_SAMPLES);
    let lead = if lead >= 4 * FRAME { lead } else { 0 };
    let expected = &counting[before.len() - lead..];
    let label = format!("{standby_chunks} chunks, then {live_samples} samples, {policy:?}");
    match policy {
        VadPolicy::Disabled => {
            assert_eq!(captured.samples, expected, "{label}");
            assert_eq!(*fed.lock().unwrap(), expected, "{label}");
        }
        _ => assert_eq!(captured.ungated.as_deref(), Some(expected), "{label}"),
    }
    assert_eq!(captured.report.pre_roll_ms, (lead * 1000 / 16_000) as u64);
    assert_eq!(
        captured.report.duration_ms,
        (expected.len() * 1000 / 16_000) as u64
    );
    assert!(captured.report.mic_start_ms.is_some());
}

#[test]
fn ring_and_live_audio_meet_with_no_gap_and_no_repeat() {
    for policy in [VadPolicy::Disabled, VadPolicy::Offline] {
        // A short ring (frame-aligned lead-in) and a full one (not aligned),
        // with whole and partial final chunks after the press.
        for (chunks, live) in [
            (3, 5 * FRAME),
            (4, 5 * FRAME),
            (17, 5 * FRAME + 77),
            (40, 9_001),
            (100, 1),
        ] {
            split_counting(chunks, live, policy);
        }
    }
}

#[test]
fn a_recording_starts_empty_after_one_stops() {
    let handoff = Handoff::default();
    let mut sink = MicSink::standby(handoff.clone());
    feed(&mut sink, &vec![0.1; FRAME * 40], FRAME);
    let (capture, _) = capture_sink(Box::new(Fixed(true)), VadPolicy::Disabled);
    give(&handoff, capture);
    feed(&mut sink, &vec![0.2; FRAME * 2], FRAME);
    assert_eq!(sink.finish().unwrap().report.pre_roll_ms, 1_000);

    // What the manager does after a stop: a fresh standby. A press at once
    // gets no audio from the last recording.
    let handoff = Handoff::default();
    let mut sink = MicSink::standby(handoff.clone());
    let (capture, _) = capture_sink(Box::new(Fixed(true)), VadPolicy::Disabled);
    give(&handoff, capture);
    feed(&mut sink, &vec![0.3; FRAME * 2], FRAME);
    let captured = sink.finish().unwrap();
    assert_eq!(captured.report.pre_roll_ms, 0);
    assert_eq!(captured.samples, vec![0.3; FRAME * 2]);
}

#[test]
fn a_handed_in_recording_that_got_no_audio_still_comes_back() {
    let handoff = Handoff::default();
    let mut sink = MicSink::standby(handoff.clone());
    feed(&mut sink, &vec![0.1; FRAME * 5], FRAME);
    let (capture, _) = capture_sink(Box::new(Fixed(true)), VadPolicy::Offline);
    give(&handoff, capture);
    let captured = sink.finish().expect("the recording comes back");
    assert!(captured.samples.is_empty());
    assert_eq!(captured.report.pre_roll_ms, 0);
    assert_eq!(captured.report.mic_start_ms, None);
    // Standing by alone hands back nothing.
    assert!(MicSink::standby(Handoff::default()).finish().is_none());
}

/* ---------- end to end, with Silero and the whispered fixture ----------- */

const MODEL: &str = "resources/models/silero-vad-v6.2-F32.gguf";
const CLIP: &str = "tests/fixtures/whisper_send_it_to_jev_tonight.wav";

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn smoothed_silero() -> Box<dyn VoiceActivityDetector> {
    let silero = SileroVad::new(root().join(MODEL), 0.3)
        .unwrap_or_else(|e| panic!("Silero model {MODEL} is needed: {e}"));
    let frame = silero.frame_samples();
    Box::new(SmoothedVad::new(
        Box::new(silero),
        frames_for_duration_ms(VAD_PREFILL_MS, frame),
        frames_for_duration_ms(VAD_OFFLINE_HANGOVER_MS, frame),
        frames_for_duration_ms(VAD_ONSET_MS, frame),
    ))
}

/// 1 s of hiss, the clip (its voice starts at its first sample), 1 s of
/// hiss; hiss under the clip too. Returns it and where the voice starts.
fn dictation() -> (Vec<f32>, usize) {
    let clip = crate::audio_toolkit::read_wav_samples(root().join(CLIP)).unwrap();
    let mut pcm = vec![0.0; 16_000];
    pcm.extend(&clip);
    pcm.extend(vec![0.0; 16_000]);
    let hiss = noise(pcm.len(), db(-70.0), 11);
    (pcm.iter().zip(hiss).map(|(s, h)| s + h).collect(), 16_000)
}

fn direct(pcm: &[f32]) -> CapturedAudio {
    let (mut sink, _) = capture_sink(smoothed_silero(), VadPolicy::Offline);
    feed(&mut sink, pcm, FRAME);
    sink.finish()
}

#[test]
fn a_press_inside_the_first_word_keeps_the_word() {
    let (pcm, onset) = dictation();
    // The press lands 280 ms into "send", on a chunk boundary.
    let press = (onset + 4_000).div_ceil(FRAME) * FRAME;

    let handoff = Handoff::default();
    let mut sink = MicSink::standby(handoff.clone());
    feed(&mut sink, &pcm[..press], FRAME);
    let (capture, fed) = capture_sink(smoothed_silero(), VadPolicy::Offline);
    give(&handoff, capture);
    feed(&mut sink, &pcm[press..], FRAME);
    let with_lead = sink.finish().unwrap();
    let lead = (with_lead.report.pre_roll_ms * 16) as usize;

    // The lead-in reaches back over the onset, by about the onset lead.
    let start = press - lead;
    assert!(
        start <= onset,
        "lead-in starts at {start}, voice at {onset}"
    );
    assert!(onset - start <= LEAD + FRAME, "lead-in starts at {start}");

    // The same as the dictation processed in one piece from there.
    let whole = direct(&pcm[start..]);
    assert_eq!(with_lead.samples, whole.samples);
    if whole.gain == 1.0 {
        assert_eq!(*fed.lock().unwrap(), whole.samples, "the live feed too");
    }
    assert_eq!(with_lead.ungated, whole.ungated);
    assert_eq!(with_lead.gain, whole.gain);
    assert_eq!(with_lead.report.verdict, GateVerdict::Speech);
    assert_eq!(
        GateReport {
            pre_roll_ms: 0,
            ..with_lead.report.clone()
        },
        whole.report
    );

    // Without it the start of the word is not there at all.
    let without = direct(&pcm[press..]);
    let saved = with_lead.ungated.unwrap();
    assert_eq!(saved.len(), without.ungated.as_ref().unwrap().len() + lead);
    assert_eq!(saved[..lead], pcm[start..press]);
    assert!(!without
        .ungated
        .unwrap()
        .windows(FRAME)
        .any(|w| w == &pcm[onset..onset + FRAME]));
}

#[test]
fn on_demand_recordings_are_unchanged() {
    let (pcm, _) = dictation();
    for pcm in [&pcm[..], &noise(32_000, db(-60.0), 5)[..]] {
        let (capture, _) = capture_sink(smoothed_silero(), VadPolicy::Offline);
        let mut sink = MicSink::recording(capture.with_press(Instant::now()));
        feed(&mut sink, pcm, FRAME);
        let through_mic = sink.finish().unwrap();
        let plain = direct(pcm);
        assert_eq!(through_mic.samples, plain.samples);
        assert_eq!(through_mic.ungated, plain.ungated);
        assert_eq!(through_mic.report.pre_roll_ms, 0);
        assert!(through_mic.report.mic_start_ms.is_some());
        assert_eq!(
            GateReport {
                mic_start_ms: None,
                ..through_mic.report
            },
            plain.report
        );
    }
}

/// What the decision at the press costs with Silero over a full ring:
/// `cargo test --lib lead_in_cost -- --ignored --nocapture`
#[test]
#[ignore]
fn lead_in_cost() {
    let (pcm, onset) = dictation();
    let mut detector = smoothed_silero();
    for (name, ring) in [
        (
            "voice",
            &pcm[onset + 4_480 - PRE_ROLL_SAMPLES..onset + 4_480],
        ),
        ("hiss", &pcm[..PRE_ROLL_SAMPLES]),
    ] {
        let mut times: Vec<f64> = (0..20)
            .map(|_| {
                let started = Instant::now();
                std::hint::black_box(lead_in_samples(detector.as_mut(), ring, 0));
                started.elapsed().as_secs_f64() * 1000.0
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "{name}: median {:.2} ms, max {:.2} ms over 20 runs",
            times[10], times[19]
        );
    }
}

/* ---------- clicks, keystrokes and the press ---------------------------- */

/// Hiss at -70 dBFS for a full ring, with loud single frames (-20 dBFS, a
/// keystroke or the key's click) at `clicks`, frame indices from the oldest
/// whole frame.
fn hiss_with_clicks(clicks: &[usize], frame: usize) -> Vec<f32> {
    let n = PRE_ROLL_SAMPLES / frame;
    let head = PRE_ROLL_SAMPLES - n * frame;
    let mut ring = noise(PRE_ROLL_SAMPLES, db(-70.0), 1);
    for (i, &k) in clicks.iter().enumerate() {
        let at = head + k * frame;
        ring[at..at + frame].copy_from_slice(&noise(frame, db(-20.0), 100 + i as u32));
    }
    ring
}

#[test]
fn a_click_or_one_loud_frame_at_the_press_attaches_nothing() {
    for clicks in [vec![N - 1], vec![N - 2], vec![N - 3, N - 1]] {
        let ring = hiss_with_clicks(&clicks, FRAME);
        assert_eq!(
            lead_in_samples(&mut Fixed(false), &ring, 0),
            0,
            "{clicks:?}"
        );
        let mut silero = smoothed_silero();
        assert_eq!(
            lead_in_samples(silero.as_mut(), &ring, 0),
            0,
            "{clicks:?}, real Silero"
        );
    }
}

#[test]
fn typing_just_before_the_press_attaches_nothing() {
    // One keystroke every 4, 6 or 8 frames (128, 192, 256 ms) up to the press.
    for every in [4, 6, 8] {
        let clicks: Vec<usize> = (0..N).rev().step_by(every).collect();
        let ring = hiss_with_clicks(&clicks, FRAME);
        assert_eq!(
            lead_in_samples(&mut Fixed(false), &ring, 0),
            0,
            "every {every}"
        );
        let mut silero = smoothed_silero();
        assert_eq!(
            lead_in_samples(silero.as_mut(), &ring, 0),
            0,
            "every {every}, real Silero"
        );
    }
}

#[test]
fn energy_alone_counts_only_in_a_run_as_long_as_the_gates_onset() {
    let onset = energy_onset_frames(FRAME);
    assert_eq!(onset, 4);
    let active = [
        true, false, true, true, true, false, true, true, true, true, false,
    ];
    let speech = frame_speech(&[false; 11], &active, onset);
    assert_eq!(
        speech,
        [false, false, false, false, false, false, true, true, true, true, false]
    );
    // Silero frames count on their own.
    let mut silero = [false; 11];
    silero[0] = true;
    assert!(frame_speech(&silero, &active, onset)[0]);
}

#[test]
fn a_voice_needs_100_ms_of_speech_in_its_run() {
    // Three Silero frames (96 ms) at the press: not a voice; four are.
    assert_eq!(decide(&[(N - 3, N)]), 0);
    assert_eq!(decide(&[(N - 4, N)]), from_frame(N - 4));
    // Scattered single frames bridged into one run count together.
    assert_eq!(
        decide(&[(N - 13, N - 12), (N - 9, N - 8), (N - 5, N - 4), (N - 1, N)]),
        from_frame(N - 13)
    );
}

#[test]
fn the_window_is_measured_from_the_press_not_the_ring_end() {
    // The voice ends 9 frames (288 ms) before the ring's end.
    let runs = [(10, N - 9)];
    assert_eq!(decide(&runs), from_frame(10));
    let speech: Vec<bool> = (0..N).map(|k| (10..N - 9).contains(&k)).collect();
    // A press one chunk (32 ms) after the ring's end is 320 ms after it.
    assert_eq!(
        lead_in_from_frames(&speech, FRAME, HEAD, PRE_ROLL_SAMPLES, FRAME),
        0
    );
    assert_eq!(
        lead_in_from_frames(&speech, FRAME, HEAD, PRE_ROLL_SAMPLES, 100),
        from_frame(10)
    );
}

/// Says voice where the frame's first sample is above 0.1.
struct ByValue;

impl VoiceActivityDetector for ByValue {
    fn push_frame<'a>(&'a mut self, frame: &'a [f32]) -> anyhow::Result<VadFrame<'a>> {
        Ok(if frame[0] > 0.1 {
            VadFrame::Speech(frame)
        } else {
            VadFrame::Noise
        })
    }

    fn frame_samples(&self) -> usize {
        FRAME
    }
}

/// Feeds whole chunks of `pcm` to `sink`, one every 32 ms from `t0`;
/// returns the time of the last one.
fn feed_at(sink: &mut MicSink, pcm: &[f32], t0: Instant) -> Instant {
    let mut at = t0;
    for (i, c) in pcm.chunks(FRAME).enumerate() {
        at = t0 + Duration::from_millis(32 * i as u64);
        sink.process_at(chunk(c, c.len()), at);
    }
    at
}

/// A standby fed 20 voice frames then 9 quiet ones (the voice ends 288 ms
/// before its last chunk), then a press `press_after` the last chunk, then
/// the next chunk `next_after` the last one. Returns the lead-in.
fn press_after_voice(press_after: Duration, next_after: Duration) -> u64 {
    let handoff = Handoff::default();
    let mut sink = MicSink::standby(handoff.clone());
    let mut pcm = vec![0.5; 20 * FRAME];
    pcm.extend(vec![0.001; 9 * FRAME]);
    let t0 = Instant::now();
    let last = feed_at(&mut sink, &pcm, t0);
    assert_eq!(handoff.last_chunk_at(), Some(last));
    let (capture, _) = capture_sink(Box::new(ByValue), VadPolicy::Disabled);
    lock(&handoff.state).capture = Some((capture, last + press_after));
    sink.process_at(chunk(&[0.001; FRAME], FRAME), last + next_after);
    sink.finish().unwrap().report.pre_roll_ms
}

#[test]
fn a_standby_measures_the_window_from_the_press() {
    let ms = Duration::from_millis;
    // Voice from frame 0 of a 29-frame ring, 20 frames long, plus the lead
    // clipped at the ring's start: the whole ring.
    assert_eq!(press_after_voice(ms(5), ms(32)), 29 * 32);
    // The press came 40 ms after the last chunk: 328 ms after the voice.
    assert_eq!(press_after_voice(ms(40), ms(45)), 0);
}

#[test]
fn the_ring_starts_over_after_a_gap_in_the_audio() {
    let handoff = Handoff::default();
    let mut sink = MicSink::standby(handoff.clone());
    let t0 = Instant::now();
    let last = feed_at(&mut sink, &vec![0.5; 10 * FRAME], t0);
    assert_eq!(sink.standby.as_ref().unwrap().ring.len(), 10 * FRAME);
    // Normal spacing keeps it; 300 ms without a chunk drops it.
    sink.process_at(
        chunk(&[0.5; FRAME], FRAME),
        last + Duration::from_millis(150),
    );
    assert_eq!(sink.standby.as_ref().unwrap().ring.len(), 11 * FRAME);
    let gap_end = last + Duration::from_millis(450);
    sink.process_at(chunk(&[0.5; FRAME], FRAME), gap_end);
    assert_eq!(sink.standby.as_ref().unwrap().ring.len(), FRAME);

    // A press whose chunk comes after a gap gets no lead-in either.
    let (capture, _) = capture_sink(Box::new(ByValue), VadPolicy::Disabled);
    lock(&handoff.state).capture = Some((capture, gap_end));
    sink.process_at(
        chunk(&[0.5; FRAME], FRAME),
        gap_end + Duration::from_millis(300),
    );
    let captured = sink.finish().unwrap();
    assert_eq!(captured.report.pre_roll_ms, 0);
    assert_eq!(captured.samples.len(), FRAME);
}

#[test]
fn a_standby_without_recent_audio_is_not_handed_a_press() {
    let ms = Duration::from_millis;
    let now = Instant::now() + ms(10_000);
    let started = now - ms(5_000);
    assert!(standby_is_live(now, started, Some(now - ms(40))));
    assert!(standby_is_live(now, started, Some(now - ms(250))));
    assert!(!standby_is_live(now, started, Some(now - ms(300))));
    // Hours of standby before a sleep: the last chunk is long gone.
    assert!(!standby_is_live(now, started, Some(now - ms(3_600_000))));
    // Never delivered: counted from its start.
    assert!(standby_is_live(now, now - ms(50), None));
    assert!(!standby_is_live(now, started, None));

    // A live one takes the recording; a stale one gives it back.
    let handoff = Handoff::default();
    let mut sink = MicSink::standby(handoff.clone());
    feed(&mut sink, &vec![0.1; FRAME * 2], FRAME);
    let (capture, _) = capture_sink(Box::new(Fixed(true)), VadPolicy::Disabled);
    assert!(handoff.hand_over(capture, Instant::now()).is_none());

    let handoff = Handoff::default();
    lock(&handoff.state).last_chunk_at = Some(Instant::now() - ms(2_000));
    let (capture, _) = capture_sink(Box::new(Fixed(true)), VadPolicy::Disabled);
    match handoff.hand_over(capture, Instant::now()) {
        None => panic!("a stale standby took the recording"),
        Some((_, silent_for)) => assert!(silent_for >= ms(2_000)),
    }
    assert!(lock(&handoff.state).capture.is_none());
}

#[test]
fn the_decision_works_with_256_sample_frames() {
    const F: usize = 256;
    let n = PRE_ROLL_SAMPLES / F;
    let head = PRE_ROLL_SAMPLES - n * F;
    let at = |start: usize| PRE_ROLL_SAMPLES - (head + start * F - LEAD);
    let decide = |from: usize, to: usize, after: usize| {
        let speech: Vec<bool> = (0..n).map(|k| (from..to).contains(&k)).collect();
        lead_in_from_frames(&speech, F, head, PRE_ROLL_SAMPLES, after)
    };
    assert_eq!(decide(40, n, 0), at(40));
    // 100 ms of voice is 7 frames of 16 ms.
    assert_eq!(decide(n - 6, n, 0), 0);
    assert_eq!(decide(n - 7, n, 0), at(n - 7));
    // The window: 18 frames (288 ms) inside, 19 (304 ms) out.
    assert_eq!(decide(20, n - 18, 0), at(20));
    assert_eq!(decide(20, n - 19, 0), 0);
    // A 400 ms pause (25 frames) splits voices.
    assert_eq!(decide(5, 15, 0).max(decide(40, n, 0)), at(40));
    assert_eq!(energy_onset_frames(F), 7);

    // Through the detectors: a whisper only energy hears, and a click.
    struct Small;
    impl VoiceActivityDetector for Small {
        fn push_frame<'a>(&'a mut self, _: &'a [f32]) -> anyhow::Result<VadFrame<'a>> {
            Ok(VadFrame::Noise)
        }
        fn frame_samples(&self) -> usize {
            F
        }
    }
    let mut ring = noise(head + 40 * F, db(-70.0), 1);
    ring.extend(noise((n - 40) * F, db(-45.0), 2));
    assert_eq!(lead_in_samples(&mut Small, &ring, 0), at(40));
    let ring = hiss_with_clicks(&[n - 3, n - 2, n - 1], F);
    assert_eq!(lead_in_samples(&mut Small, &ring, 0), 0);
}
