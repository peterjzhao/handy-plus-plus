//! The whisper-safe speech gate a recording's audio passes through.
//!
//! A frame is activity when Silero's smoothing keeps it OR the energy
//! detector finds it well above the recording's own noise floor, so
//! whispered (unvoiced) speech counts. The gate trims leading and trailing
//! inactivity and shortens long pauses: from the first activity on, every
//! frame is passed except the middle of a pause longer than 2 s, and only
//! the frames after the last activity's hangover are left out. Pauses are
//! held back until activity resumes, so what is released live is exactly
//! what the model gets at the end, and the streaming and long-form paths see
//! the same audio as a batch run.
//!
//! The ungated recording is kept alongside (it is what is saved), up to a
//! cap. Past the cap the gate falls back to Silero alone, as before.

use crate::audio_toolkit::vad::{EnergyDetector, ENERGY_MARGIN_DB};

/// Ungated audio kept per recording: 10 minutes at 16 kHz.
pub const UNGATED_CAP_SAMPLES: usize = 10 * 60 * 16_000;

/// Without Silero's agreement a recording is speech only with a run of
/// energy activity this long (gaps of up to `RUN_BRIDGE_FRAMES` bridged)...
const MIN_ENERGY_RUN_MS: usize = 300;
const RUN_BRIDGE_FRAMES: usize = 2;
/// ...and this much energy activity in all. A click, a rustle or a few
/// keystrokes stay out; a lone whispered "yes" may too.
const MIN_ENERGY_TOTAL_MS: usize = 450;

/// A pause with no activity longer than this is shortened...
const LONG_PAUSE_MS: usize = 2_000;
/// ...to this much at each end.
const PAUSE_KEEP_MS: usize = 500;

/// Quiet recordings are lifted toward this speech level (median level of
/// the active frames), dBFS.
const TARGET_SPEECH_DB: f32 = -20.0;
/// Never lift by more than this.
const MAX_GAIN_DB: f32 = 30.0;
/// Smaller corrections are not worth giving up the live decode for: only
/// speech at about -35 dBFS or quieter is lifted.
const MIN_GAIN_DB: f32 = 15.0;
/// Gain never pushes the robust peak past this; louder samples are
/// soft-clipped toward 1.0.
const PEAK_LIMIT: f32 = 0.9;
/// The robust peak: this quantile of |x|, so one click does not set it.
const PEAK_QUANTILE: f32 = 0.999;

const SAMPLE_RATE: usize = 16_000;

pub struct GateTiming {
    pub prefill_frames: usize,
    pub hangover_frames: usize,
    pub onset_frames: usize,
}

/// Counts for the recording's report.
#[derive(Debug, Default, Clone, Copy)]
pub struct GateStats {
    pub frames_in: usize,
    /// Real samples in, padding left out.
    pub samples_in: usize,
    /// Frames Silero's smoothing kept.
    pub silero_frames: usize,
    /// Frames the energy detector found active.
    pub energy_frames: usize,
    /// The longest run of energy activity, gaps of two frames bridged.
    pub longest_energy_run: usize,
    /// Frames left out of shortened pauses.
    pub pause_frames_cut: usize,
    /// The recording outgrew the ungated cap and fell back to Silero alone.
    pub overflowed: bool,
}

pub struct SpeechGate {
    frame: usize,
    timing: GateTiming,
    cap: usize,
    energy: EnergyDetector,
    /// The ungated recording, real samples only. Freed at the cap.
    ungated: Vec<f32>,
    /// Each frame's level, for reaching back to where speech began.
    levels: Vec<f32>,
    /// Levels of the energy-active frames, for the speech level.
    active_levels: Vec<f32>,
    overflowed: bool,
    /// Frames before this one are released or dropped.
    released_to: usize,
    started: bool,
    /// The last frame either detector fired on.
    last_activity: usize,
    /// The last frame the hangover releases live.
    keep_until: usize,
    /// Consecutive energy-active frames, for the live onset.
    energy_run: usize,
    /// Start of the current bridged energy run, and its last active frame.
    bridged_start: usize,
    last_energy: Option<usize>,
    stats: GateStats,
}

/// What a finished gate hands back.
pub struct GateResult {
    /// False: no speech, so the recording yields nothing.
    pub speech: bool,
    /// The ungated recording, or `None` past the cap.
    pub ungated: Option<Vec<f32>>,
    /// Median level of the energy-active frames, dBFS.
    pub speech_level_db: Option<f32>,
    pub floor_db: Option<f32>,
    pub stats: GateStats,
}

impl SpeechGate {
    pub fn new(frame: usize, sample_rate: u32, timing: GateTiming, cap: usize) -> Self {
        Self {
            frame,
            timing,
            cap,
            energy: EnergyDetector::new(sample_rate),
            ungated: Vec::new(),
            levels: Vec::new(),
            active_levels: Vec::new(),
            overflowed: false,
            released_to: 0,
            started: false,
            last_activity: 0,
            keep_until: 0,
            energy_run: 0,
            bridged_start: 0,
            last_energy: None,
            stats: GateStats::default(),
        }
    }

    fn frames_for_ms(&self, ms: usize) -> usize {
        (ms * SAMPLE_RATE / 1000).div_ceil(self.frame)
    }

    fn frames(&self, from: usize, to: usize) -> &[f32] {
        let end = (to * self.frame).min(self.ungated.len());
        &self.ungated[(from * self.frame).min(end)..end]
    }

    /// Feeds one frame: `real` is its real samples (the last one can be
    /// short), `silero` what Silero's smoothing released on it (it can hold
    /// pre-roll frames), if anything. Passes the audio to release now to
    /// `emit`, in order.
    pub fn push(&mut self, real: &[f32], silero: Option<&[f32]>, emit: &mut dyn FnMut(&[f32])) {
        let i = self.stats.frames_in;
        self.stats.frames_in += 1;
        self.stats.samples_in += real.len();
        let energy = self.energy.push(real);
        if energy.active {
            self.stats.energy_frames += 1;
            self.energy_run += 1;
            if !self.overflowed {
                self.active_levels.push(energy.level_db);
            }
            if self
                .last_energy
                .is_none_or(|last| i - last - 1 > RUN_BRIDGE_FRAMES)
            {
                self.bridged_start = i;
            }
            self.last_energy = Some(i);
            self.stats.longest_energy_run = self
                .stats
                .longest_energy_run
                .max(i + 1 - self.bridged_start);
        } else {
            self.energy_run = 0;
        }
        // Silero releases whole frames ending with this one.
        let silero_frames = silero.map_or(0, |s| s.len().div_ceil(self.frame));
        if silero_frames > 0 {
            self.stats.silero_frames += 1;
        }

        if !self.overflowed && self.ungated.len() + real.len() > self.cap {
            log::warn!(
                "Recording passed {} s; gating the rest with Silero alone",
                self.cap / SAMPLE_RATE
            );
            self.overflowed = true;
            self.stats.overflowed = true;
            self.ungated = Vec::new();
            self.levels = Vec::new();
        }
        if self.overflowed {
            // Today's behaviour: Silero's release, minus frames already passed.
            if let Some(silero) = silero {
                let from = (i + 1).saturating_sub(silero_frames);
                let skip = (self.released_to.saturating_sub(from) * self.frame).min(silero.len());
                self.released_to = i + 1;
                emit(&silero[skip..]);
            }
            return;
        }
        self.ungated.extend_from_slice(real);
        self.levels.push(energy.level_db);

        let silero_fires = silero_frames > 0;
        let energy_fires =
            energy.active && (self.started || self.energy_run >= self.timing.onset_frames);
        let hangover = if energy_fires {
            self.timing.hangover_frames
        } else {
            // Silero's own release already includes its hangover.
            0
        };

        if !self.started {
            if !silero_fires && !energy_fires {
                return;
            }
            let mut start = usize::MAX;
            if silero_fires {
                start = i + 1 - silero_frames;
            }
            if energy_fires {
                start = start.min(self.energy_onset(i + 1 - self.energy_run));
            }
            self.started = true;
            self.released_to = start;
            self.last_activity = i;
            self.keep_until = i + hangover;
            emit(self.frames(start, i + 1));
            self.released_to = i + 1;
            return;
        }

        if silero_fires || energy_fires {
            let gap = i - self.last_activity - 1;
            if gap > self.frames_for_ms(LONG_PAUSE_MS) {
                // A long pause: its first and last half second only.
                let keep = self.frames_for_ms(PAUSE_KEEP_MS);
                let head_end = (self.last_activity + 1 + keep).max(self.released_to);
                let tail_start = (i - keep).max(head_end);
                self.stats.pause_frames_cut += tail_start - head_end;
                emit(self.frames(self.released_to, head_end));
                emit(self.frames(tail_start, i + 1));
            } else {
                emit(self.frames(self.released_to, i + 1));
            }
            self.released_to = i + 1;
            self.last_activity = i;
            self.keep_until = self.keep_until.max(i + hangover);
        } else if i <= self.keep_until {
            emit(self.frames(self.released_to, i + 1));
            self.released_to = i + 1;
        }
        // Otherwise a pause: held until activity resumes, dropped if it never
        // does.
    }

    /// Where speech that energy just found began: back from its onset run
    /// through earlier frames above the floor as it stands now (the floor
    /// may only just have settled, as when whispering starts at once),
    /// bridging gaps shorter than the pre-roll, then the pre-roll.
    fn energy_onset(&self, run_start: usize) -> usize {
        let mut start = run_start;
        if let Some(floor) = self.energy.floor_db() {
            let threshold = floor + ENERGY_MARGIN_DB;
            for k in (0..run_start).rev() {
                if start - k > self.timing.prefill_frames {
                    break;
                }
                if self.levels[k] > threshold {
                    start = k;
                }
            }
        }
        start.saturating_sub(self.timing.prefill_frames)
    }

    pub fn finish(mut self) -> GateResult {
        let energy_speech = self.stats.longest_energy_run >= self.frames_for_ms(MIN_ENERGY_RUN_MS)
            && self.stats.energy_frames >= self.frames_for_ms(MIN_ENERGY_TOTAL_MS);
        let speech = self.started && (self.stats.silero_frames > 0 || energy_speech);
        let speech_level_db = median(&mut self.active_levels);
        GateResult {
            speech,
            ungated: (!self.overflowed).then_some(self.ungated),
            speech_level_db,
            floor_db: self.energy.floor_db(),
            stats: self.stats,
        }
    }
}

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let mid = values.len() / 2;
    let (_, m, _) = values.select_nth_unstable_by(mid, f32::total_cmp);
    Some(*m)
}

/// Lifts a quiet recording in place: the speech level toward the target,
/// capped, and only when the correction is large. The gain is limited so the
/// robust peak stays under the limit; the few samples still above it are
/// soft-clipped. No speech level (nothing rose above the floor) means no
/// boost. Returns the gain applied, 1.0 for none.
pub fn apply_quiet_gain(samples: &mut [f32], speech_level_db: Option<f32>) -> f32 {
    let Some(level) = speech_level_db else {
        return 1.0;
    };
    let gain_db = (TARGET_SPEECH_DB - level).min(MAX_GAIN_DB);
    if gain_db < MIN_GAIN_DB || samples.is_empty() {
        return 1.0;
    }
    let mut magnitudes: Vec<f32> = samples.iter().map(|s| s.abs()).collect();
    let at = ((magnitudes.len() - 1) as f32 * PEAK_QUANTILE) as usize;
    let (_, &mut peak, _) = magnitudes.select_nth_unstable_by(at, f32::total_cmp);
    let mut gain = 10f32.powf(gain_db / 20.0);
    if peak > 0.0 {
        gain = gain.min(PEAK_LIMIT / peak);
    }
    if 20.0 * gain.log10() < MIN_GAIN_DB {
        return 1.0;
    }
    for s in samples.iter_mut() {
        *s = soft_clip(*s * gain);
    }
    gain
}

/// Identity up to the limit, then a smooth knee that never reaches 1.0.
fn soft_clip(x: f32) -> f32 {
    let magnitude = x.abs();
    if magnitude <= PEAK_LIMIT {
        return x;
    }
    let headroom = 1.0 - PEAK_LIMIT;
    (PEAK_LIMIT + headroom * ((magnitude - PEAK_LIMIT) / headroom).tanh()).copysign(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_toolkit::vad::{
        frames_for_duration_ms, VAD_OFFLINE_HANGOVER_MS, VAD_PREFILL_MS,
    };

    const FRAME: usize = 512;
    /// Production timing for 512-sample frames.
    const PREFILL: usize = frames_for_duration_ms(VAD_PREFILL_MS, FRAME);
    const HANGOVER: usize = frames_for_duration_ms(VAD_OFFLINE_HANGOVER_MS, FRAME);
    const ONSET: usize = frames_for_duration_ms(100, FRAME);

    fn timing() -> GateTiming {
        GateTiming {
            prefill_frames: PREFILL,
            hangover_frames: HANGOVER,
            onset_frames: ONSET,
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

    /// `(frames, dBFS)` segments of noise, each with its own seed.
    fn segments(parts: &[(usize, f32)]) -> Vec<f32> {
        parts
            .iter()
            .enumerate()
            .flat_map(|(n, &(frames, level))| noise(frames * FRAME, db(level), n as u32 + 1))
            .collect()
    }

    /// Runs whole frames through a gate; `silero` says which frames Silero
    /// keeps (one frame each, no pre-roll). Returns the released audio and
    /// the result.
    fn run(pcm: &[f32], silero: &dyn Fn(usize) -> bool, cap: usize) -> (Vec<f32>, GateResult) {
        let mut gate = SpeechGate::new(FRAME, 16_000, timing(), cap);
        let mut out = Vec::new();
        for (i, frame) in pcm.chunks(FRAME).enumerate() {
            let kept = silero(i).then_some(frame);
            gate.push(frame, kept, &mut |audio| out.extend_from_slice(audio));
        }
        (out, gate.finish())
    }

    fn no_silero(_: usize) -> bool {
        false
    }

    #[test]
    fn whisper_silero_misses_is_kept_with_its_pause_and_trimmed_at_both_ends() {
        let pcm = segments(&[
            (40, -70.0),
            (20, -45.0),
            (30, -70.0),
            (20, -45.0),
            (40, -70.0),
        ]);
        let (out, result) = run(&pcm, &no_silero, UNGATED_CAP_SAMPLES);
        assert!(result.speech);
        assert_eq!(result.stats.silero_frames, 0);
        // Pre-roll before the first whisper, both whispers and the pause
        // between them, then the hangover; the rest of each end is gone.
        assert_eq!(out, pcm[(40 - PREFILL) * FRAME..(110 + HANGOVER) * FRAME]);
        assert_eq!(result.ungated.unwrap(), pcm);
    }

    #[test]
    fn voiced_words_around_a_whisper_keep_the_whisper() {
        let pcm = segments(&[
            (40, -70.0),
            (20, -40.0),
            (20, -50.0),
            (20, -40.0),
            (40, -70.0),
        ]);
        // Silero hears the voiced words either side, not the whisper.
        let voiced = |i: usize| (40..60).contains(&i) || (80..100).contains(&i);
        let (out, result) = run(&pcm, &voiced, UNGATED_CAP_SAMPLES);
        assert!(result.speech);
        // The scripted Silero has no pre-roll, so audio starts where it does.
        assert_eq!(out, pcm[40 * FRAME..(100 + HANGOVER) * FRAME]);
    }

    #[test]
    fn whispering_from_the_first_frame_is_kept_from_the_first_frame() {
        // Syllables and short gaps from frame 0, then the room.
        let mut parts = Vec::new();
        for _ in 0..6 {
            parts.extend([(6, -45.0), (2, -70.0)]);
        }
        parts.push((40, -70.0));
        let pcm = segments(&parts);
        let (out, result) = run(&pcm, &no_silero, UNGATED_CAP_SAMPLES);
        assert!(result.speech);
        assert_eq!(out[..FRAME], pcm[..FRAME]);
        assert!(out.len() >= 48 * FRAME);
    }

    #[test]
    fn silence_and_steady_noise_yield_nothing() {
        for pcm in [vec![0.0; FRAME * 60], segments(&[(60, -55.0)])] {
            let (out, result) = run(&pcm, &no_silero, UNGATED_CAP_SAMPLES);
            assert!(out.is_empty());
            assert!(!result.speech);
        }
    }

    #[test]
    fn a_quiet_first_frame_does_not_turn_room_noise_into_speech() {
        let pcm = segments(&[(1, -85.0), (80, -60.0)]);
        let (out, result) = run(&pcm, &no_silero, UNGATED_CAP_SAMPLES);
        assert!(out.is_empty());
        assert!(!result.speech);
    }

    #[test]
    fn short_sounds_are_not_speech_even_when_the_gate_starts() {
        // A rustle of 8 frames (256 ms), then a thump and two keystrokes:
        // over 6 active frames in all, but no 300 ms run.
        let pcm = segments(&[
            (40, -65.0),
            (8, -40.0),
            (20, -65.0),
            (3, -35.0),
            (10, -65.0),
            (2, -40.0),
            (10, -65.0),
            (2, -40.0),
            (30, -65.0),
        ]);
        let (out, result) = run(&pcm, &no_silero, UNGATED_CAP_SAMPLES);
        assert!(!out.is_empty(), "the gate started and fed audio live");
        assert!(!result.speech);
    }

    #[test]
    fn a_short_whisper_with_gaps_is_speech() {
        // 10 + 2 + 10 frames: a bridged 704 ms run.
        let pcm = segments(&[
            (40, -70.0),
            (10, -45.0),
            (2, -70.0),
            (10, -45.0),
            (40, -70.0),
        ]);
        let (_, result) = run(&pcm, &no_silero, UNGATED_CAP_SAMPLES);
        assert_eq!(result.stats.longest_energy_run, 22);
        assert!(result.speech);
    }

    #[test]
    fn silero_alone_still_keeps_speech() {
        let pcm = segments(&[(40, -40.0)]);
        let (out, result) = run(&pcm, &|i| (10..20).contains(&i), UNGATED_CAP_SAMPLES);
        assert!(result.speech);
        assert_eq!(out, pcm[10 * FRAME..20 * FRAME]);
    }

    #[test]
    fn a_long_pause_is_shortened_to_its_ends_and_short_ones_kept() {
        let keep = (PAUSE_KEEP_MS * 16).div_ceil(FRAME);
        // 3 s and 1.5 s pauses between whispers.
        let pcm = segments(&[
            (40, -70.0),
            (20, -45.0),
            (94, -70.0),
            (20, -45.0),
            (47, -70.0),
            (20, -45.0),
            (40, -70.0),
        ]);
        let (out, result) = run(&pcm, &no_silero, UNGATED_CAP_SAMPLES);
        let mut expected = pcm[(40 - PREFILL) * FRAME..(60 + keep) * FRAME].to_vec();
        expected.extend_from_slice(&pcm[(154 - keep) * FRAME..(241 + HANGOVER) * FRAME]);
        assert_eq!(result.stats.pause_frames_cut, 94 - 2 * keep);
        assert_eq!(out, expected);
    }

    #[test]
    fn thirty_seconds_of_whispering_is_kept_whole() {
        // Syllables at changing levels, a short gap every second.
        let mut parts = vec![(30, -70.0)];
        for n in 0..30 {
            let a = -44.0 - (n % 3) as f32 * 3.0;
            parts.extend([(8, a), (8, a - 6.0), (8, a - 2.0), (2, -62.0), (5, -70.0)]);
        }
        parts.push((30, -70.0));
        let pcm = segments(&parts);
        let (out, result) = run(&pcm, &no_silero, UNGATED_CAP_SAMPLES);
        assert!(result.speech);
        assert_eq!(result.stats.pause_frames_cut, 0);
        let speech = 30 * FRAME..(30 + 30 * 31) * FRAME;
        assert_eq!(out[PREFILL * FRAME..][..speech.len()], pcm[speech]);
    }

    #[test]
    fn a_fan_that_starts_later_stops_counting() {
        let pcm = segments(&[(31, -70.0), (62, -45.0), (375, -58.0)]);
        let (out, _) = run(&pcm, &no_silero, UNGATED_CAP_SAMPLES);
        // Well short of the 12 s of fan the old floor sent.
        assert!(out.len() < 250 * FRAME, "sent {} frames", out.len() / FRAME);
    }

    #[test]
    fn past_the_cap_it_falls_back_to_silero_and_frees_the_ungated_copy() {
        let pcm = segments(&[(40, -70.0), (20, -45.0), (60, -70.0)]);
        // Silero keeps frames 100..103 only; the cap is hit at frame 90.
        let (out, result) = run(&pcm, &|i| (100..103).contains(&i), 90 * FRAME);
        assert!(result.stats.overflowed);
        assert!(result.ungated.is_none());
        let mut expected = pcm[(40 - PREFILL) * FRAME..(60 + HANGOVER) * FRAME].to_vec();
        expected.extend_from_slice(&pcm[100 * FRAME..103 * FRAME]);
        assert_eq!(out, expected);
    }

    fn gain_of(samples: &[f32], level: Option<f32>) -> f32 {
        apply_quiet_gain(&mut samples.to_vec(), level)
    }

    #[test]
    fn quiet_gain_lifts_quiet_speech_within_limits() {
        let samples = noise(16_000, db(-45.0), 1);
        assert!((20.0 * gain_of(&samples, Some(-45.0)).log10() - 25.0).abs() < 0.01);
        // Capped at 30 dB.
        let gain = gain_of(&noise(16_000, db(-70.0), 1), Some(-70.0));
        assert!((20.0 * gain.log10() - 30.0).abs() < 0.01);
        // Normal voice on a quiet mic (-32 dBFS) and no speech: no boost.
        assert_eq!(gain_of(&samples, Some(-32.0)), 1.0);
        assert_eq!(gain_of(&samples, None), 1.0);
    }

    #[test]
    fn one_click_does_not_cancel_the_gain_and_is_soft_clipped() {
        let mut samples = noise(32_000, db(-45.0), 1);
        samples[20_000] = 0.4;
        let gain = apply_quiet_gain(&mut samples, Some(-45.0));
        assert!((20.0 * gain.log10() - 25.0).abs() < 0.01);
        assert!(samples.iter().all(|s| s.abs() <= 1.0));
        assert!(samples[20_000] > PEAK_LIMIT);
    }

    #[test]
    fn the_speech_level_is_the_median_so_a_click_does_not_raise_it() {
        let mut pcm = segments(&[(40, -70.0), (30, -45.0)]);
        pcm.extend(segments(&[(1, -10.0), (30, -70.0)]));
        let (_, result) = run(&pcm, &no_silero, UNGATED_CAP_SAMPLES);
        let level = result.speech_level_db.unwrap();
        assert!((level + 45.0).abs() < 2.0, "speech level {level}");
    }
}
