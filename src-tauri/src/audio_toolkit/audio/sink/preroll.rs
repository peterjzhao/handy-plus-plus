//! The lead-in of an always-on microphone.
//!
//! With the microphone always on, the stream stays open between recordings
//! and a standby sink keeps the last second of it in memory. When a key
//! press finds the user already talking, the part of that second that holds
//! their voice becomes the start of the recording, so the first word is not
//! lost. Nothing else runs while standing by: no speech model and no events.
//! The ring is never written anywhere; it lives and dies with the sink.
//!
//! handy-recorder discards audio while no recording runs, so standing by is
//! itself a recording into a `MicSink`; a press hands the real recording to
//! it, and it switches on the delivery thread between two chunks, so the
//! lead-in and the live audio meet with no gap and no repeat. A press is
//! handed over only while the standby is receiving audio; otherwise the
//! caller starts the recording the ordinary way.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use handy_recorder::{AudioChunk, Sink};

use super::{energy_onset_frames, CaptureSink, CapturedAudio};
use crate::audio_toolkit::vad::{EnergyDetector, VoiceActivityDetector, ENERGY_MARGIN_DB};

const SAMPLE_RATE: usize = 16_000;

/// Audio kept while standing by, and the most a recording is given.
pub const PRE_ROLL_MS: usize = 1_000;
/// The voice is still going at the press if a speech frame ends within this
/// long before it.
pub const PRESS_WINDOW_MS: usize = 300;
/// Walking back to where the voice started, gaps up to this long are bridged.
pub const VOICE_GAP_MS: usize = 300;
/// The run of voice reaching the window needs this much speech in it, so a
/// click, a keystroke or a chime is not a voice.
pub const MIN_VOICE_MS: usize = 100;
/// Audio kept before the voice's first speech frame, for its onset.
pub const ONSET_LEAD_MS: usize = 90;
/// A standby whose last chunk is older than this at the press is not
/// delivering: the press records the ordinary way instead.
pub const STANDBY_STALE_MS: u64 = 250;
/// Chunks further apart than this mean audio was lost between them: the
/// ring starts over rather than join audio from before the gap.
pub const RING_GAP_MS: u64 = 200;

const fn samples_for_ms(ms: usize) -> usize {
    ms * SAMPLE_RATE / 1000
}

pub const PRE_ROLL_SAMPLES: usize = samples_for_ms(PRE_ROLL_MS);

/// The most recent audio, up to a fixed number of samples; older samples
/// are overwritten first.
pub struct PreRollRing {
    samples: VecDeque<f32>,
    capacity: usize,
}

impl PreRollRing {
    pub fn new(capacity: usize) -> Self {
        Self {
            samples: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    pub fn push(&mut self, audio: &[f32]) {
        let audio = &audio[audio.len().saturating_sub(self.capacity)..];
        let overflow = (self.samples.len() + audio.len()).saturating_sub(self.capacity);
        self.samples.drain(..overflow);
        self.samples.extend(audio);
    }

    pub fn clear(&mut self) {
        self.samples.clear();
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.samples.len()
    }

    /// Empties the ring, oldest sample first.
    pub fn take(&mut self) -> Vec<f32> {
        self.samples.drain(..).collect()
    }
}

/// How many samples at the end of `ring` to give the recording. The ring
/// ends `press_after_end` samples before the press. A frame is speech if the
/// detector's own verdict (from a fresh state) says so, or if it is in a run
/// of energy activity (against the ring's own noise floor) as long as the
/// gate needs to start on energy alone. The detector is left reset.
pub fn lead_in_samples(
    detector: &mut dyn VoiceActivityDetector,
    ring: &[f32],
    press_after_end: usize,
) -> usize {
    let frame = detector.frame_samples();
    let n = ring.len() / frame;
    if n == 0 {
        return 0;
    }
    // Frames end at the ring's end; a partial frame at its oldest end is not
    // judged.
    let head = ring.len() - n * frame;
    let frames: Vec<&[f32]> = ring[head..].chunks_exact(frame).collect();

    detector.reset();
    let silero: Vec<bool> = frames
        .iter()
        .map(|f| detector.frame_is_voice(f).unwrap_or(false))
        .collect();
    detector.reset();

    let mut energy = EnergyDetector::new(SAMPLE_RATE as u32);
    let judged: Vec<_> = frames.iter().map(|f| energy.push(f)).collect();
    let threshold = energy.floor_db().map(|floor| floor + ENERGY_MARGIN_DB);
    let active: Vec<bool> = judged
        .iter()
        .map(|e| e.counted && threshold.is_some_and(|t| e.level_db > t))
        .collect();
    let speech = frame_speech(&silero, &active, energy_onset_frames(frame));
    lead_in_from_frames(&speech, frame, head, ring.len(), press_after_end)
}

/// A frame is speech if Silero says so, or if energy is active on it within
/// a run of at least `onset_frames` consecutive active frames.
fn frame_speech(silero: &[bool], energy: &[bool], onset_frames: usize) -> Vec<bool> {
    let mut speech = silero.to_vec();
    let mut k = 0;
    while k < energy.len() {
        if !energy[k] {
            k += 1;
            continue;
        }
        let run_end = (k..energy.len())
            .find(|&j| !energy[j])
            .unwrap_or(energy.len());
        if run_end - k >= onset_frames {
            speech[k..run_end].iter_mut().for_each(|s| *s = true);
        }
        k = run_end;
    }
    speech
}

/// The decision on per-frame verdicts. `speech[k]` covers samples
/// `head + k * frame..` of a ring `ring_len` long, which ends
/// `press_after_end` samples before the press.
fn lead_in_from_frames(
    speech: &[bool],
    frame: usize,
    head: usize,
    ring_len: usize,
    press_after_end: usize,
) -> usize {
    let n = speech.len();
    let Some(last) = speech.iter().rposition(|&s| s) else {
        return 0;
    };
    if (n - 1 - last) * frame + press_after_end > samples_for_ms(PRESS_WINDOW_MS) {
        return 0;
    }
    let gap = samples_for_ms(VOICE_GAP_MS);
    let mut start = last;
    for k in (0..last).rev() {
        if (start - k - 1) * frame > gap {
            break;
        }
        if speech[k] {
            start = k;
        }
    }
    let voiced = speech[start..=last].iter().filter(|&&s| s).count();
    if voiced * frame < samples_for_ms(MIN_VOICE_MS) {
        return 0;
    }
    let onset = head + start * frame;
    let from = onset.saturating_sub(samples_for_ms(ONSET_LEAD_MS));
    (ring_len - from).min(PRE_ROLL_SAMPLES)
}

/// Whether a standby that started at `started_at` and last got a chunk at
/// `last_chunk_at` is still receiving audio at `now`. One that never got a
/// chunk counts from its start.
pub fn standby_is_live(now: Instant, started_at: Instant, last_chunk_at: Option<Instant>) -> bool {
    now.saturating_duration_since(last_chunk_at.unwrap_or(started_at))
        <= Duration::from_millis(STANDBY_STALE_MS)
}

#[derive(Default)]
struct HandoffState {
    /// A recording handed over by a press, and when the key was pressed.
    capture: Option<(CaptureSink, Instant)>,
    /// When the standby last got a chunk.
    last_chunk_at: Option<Instant>,
}

/// Shared between a standby sink and the manager: where a press hands its
/// recording over, and when the standby last heard from the microphone.
#[derive(Clone)]
pub struct Handoff {
    state: Arc<Mutex<HandoffState>>,
    started_at: Instant,
}

impl Default for Handoff {
    fn default() -> Self {
        Self {
            state: Arc::default(),
            started_at: Instant::now(),
        }
    }
}

impl Handoff {
    /// Hands `capture` to the standby if it is receiving audio: it starts at
    /// the standby's next chunk, after the lead-in. Otherwise it comes back
    /// (`Some`), with how long the standby has been without audio.
    #[must_use]
    pub fn hand_over(
        &self,
        capture: CaptureSink,
        pressed_at: Instant,
    ) -> Option<(CaptureSink, Duration)> {
        let mut state = lock(&self.state);
        let now = Instant::now();
        if !standby_is_live(now, self.started_at, state.last_chunk_at) {
            let since = state.last_chunk_at.unwrap_or(self.started_at);
            return Some((capture, now.saturating_duration_since(since)));
        }
        state.capture = Some((capture, pressed_at));
        None
    }

    #[cfg(test)]
    fn last_chunk_at(&self) -> Option<Instant> {
        lock(&self.state).last_chunk_at
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Standby {
    ring: PreRollRing,
    handoff: Handoff,
}

/// What an open microphone records into: a recording, or (always-on) the
/// standby that a recording is handed to.
pub struct MicSink {
    standby: Option<Standby>,
    capture: Option<CaptureSink>,
    /// Started as a standby: the recorder's own counts for this recording
    /// (dropped frames, duration) span the standby too.
    from_standby: bool,
    /// Samples short of a whole frame: a lead-in that is not whole frames
    /// shifts the frame grid, and the capture takes whole frames only.
    carry: Vec<f32>,
}

impl MicSink {
    /// A recording from its first chunk, with no lead-in.
    pub fn recording(capture: CaptureSink) -> Self {
        Self {
            standby: None,
            capture: Some(capture),
            from_standby: false,
            carry: Vec::new(),
        }
    }

    /// Standing by: keeps the last `PRE_ROLL_MS` and starts the recording
    /// handed over through `handoff` at the next chunk, with its lead-in.
    pub fn standby(handoff: Handoff) -> Self {
        Self {
            standby: Some(Standby {
                ring: PreRollRing::new(PRE_ROLL_SAMPLES),
                handoff,
            }),
            capture: None,
            from_standby: true,
            carry: Vec::new(),
        }
    }

    /// Started as a standby, so the recorder's counts span more than the
    /// recording.
    pub fn from_standby(&self) -> bool {
        self.from_standby
    }

    /// The recording, even one handed over that never got a chunk. `None`
    /// when none was handed over.
    pub fn into_capture(mut self) -> Option<CaptureSink> {
        self.capture.take().or_else(|| {
            self.standby
                .take()
                .and_then(|s| lock(&s.handoff.state).capture.take())
                .map(|(capture, _)| capture)
        })
    }

    /// Finishes the recording; `None` when none was handed over.
    pub fn finish(mut self) -> Option<CapturedAudio> {
        if !self.carry.is_empty() {
            if let Some(capture) = self.capture.as_mut() {
                let mut last = std::mem::take(&mut self.carry);
                let real = last.len();
                last.resize(capture.frame_samples(), 0.0);
                capture.process_chunk(mono_chunk(&last, real));
            }
        }
        self.into_capture().map(CaptureSink::finish)
    }

    /// The ring decides the lead-in: `press_after_end` is how far the press
    /// came after the ring's last sample.
    fn begin(&mut self, mut capture: CaptureSink, ring: Vec<f32>, press_after_end: usize) {
        let lead = lead_in_samples(capture.vad.detector.as_mut(), &ring, press_after_end);
        capture.pre_roll_samples = lead;
        self.capture = Some(capture);
        self.feed(&ring[ring.len() - lead..]);
    }

    /// Passes `audio` on in whole frames, keeping the rest for later.
    fn feed(&mut self, audio: &[f32]) {
        let Some(capture) = self.capture.as_mut() else {
            return;
        };
        let frame = capture.frame_samples();
        self.carry.extend_from_slice(audio);
        let whole = self.carry.len() / frame * frame;
        for f in self.carry[..whole].chunks_exact(frame) {
            capture.process_chunk(mono_chunk(f, frame));
        }
        self.carry.drain(..whole);
    }

    /// `process_chunk` with the chunk's arrival time given.
    fn process_at(&mut self, chunk: AudioChunk<'_>, now: Instant) {
        // Mono by construction: the recorder mixes down or picks one channel.
        let real = &chunk.samples[..chunk.valid_frames];
        if self.capture.is_none() {
            let Some(standby) = self.standby.as_mut() else {
                return;
            };
            let (armed, previous) = {
                let mut state = lock(&standby.handoff.state);
                let previous = state.last_chunk_at;
                let armed = state.capture.take();
                if armed.is_none() {
                    state.last_chunk_at = Some(now);
                }
                (armed, previous)
            };
            // Audio was lost since the last chunk: what the ring holds is
            // not continuous with this chunk.
            if previous.is_some_and(|at| {
                now.saturating_duration_since(at) > Duration::from_millis(RING_GAP_MS)
            }) {
                standby.ring.clear();
            }
            let Some((capture, pressed_at)) = armed else {
                standby.ring.push(real);
                return;
            };
            let press_after_end = previous.map_or(0, |at| {
                let after = pressed_at.saturating_duration_since(at);
                (after.as_micros() as usize * SAMPLE_RATE / 1_000_000)
                    .min(samples_for_ms(PRESS_WINDOW_MS))
            });
            let ring = standby.ring.take();
            self.standby = None;
            self.begin(capture, ring, press_after_end);
        }
        if self.carry.is_empty() {
            if let Some(capture) = self.capture.as_mut() {
                capture.process_chunk(chunk);
            }
        } else {
            self.feed(real);
        }
    }
}

fn mono_chunk(samples: &[f32], valid_frames: usize) -> AudioChunk<'_> {
    AudioChunk {
        samples,
        sample_rate: SAMPLE_RATE as u32,
        channels: 1,
        valid_frames,
    }
}

impl Sink for MicSink {
    fn process_chunk(&mut self, chunk: AudioChunk<'_>) {
        self.process_at(chunk, Instant::now());
    }
}

#[cfg(test)]
mod tests;
