//! Energy-based activity against the recording's own noise floor.
//!
//! Silero is trained on voiced speech and scores whispering (unvoiced speech)
//! as noise. Whispering still lifts the level well above the room and the
//! microphone's own hiss, so a frame clearly louder than the quietest part of
//! the same recording counts as activity.

/// Histogram of frame levels from -120 to 0 dBFS in half-decibel bins.
const MIN_DB: f32 = -120.0;
const BIN_DB: f32 = 0.5;
const BINS: usize = 240;

/// A frame this far above the floor is active.
pub const MARGIN_DB: f32 = 10.0;
/// Quieter frames are digital silence (a muted or just-opened microphone):
/// never active and never part of the floor.
const SILENCE_DB: f32 = -100.0;
/// Frames with an unbroken run of exact zeros longer than this share of the
/// frame are a device ramping in: kept out of the floor and never active.
/// (Scattered zeros are just quiet 16-bit audio.)
const MAX_ZERO_RUN_SHARE: f32 = 0.1;
/// The floor is this quantile of the levels heard, plus one frame, so a
/// single odd frame early on is not the floor.
const FLOOR_QUANTILE: f32 = 0.1;
/// Nothing is active until the floor rests on this many frames.
const MIN_FLOOR_FRAMES: u32 = 10;
/// Older frames weigh half as much after this long, so the floor follows a
/// noise that starts mid-recording.
const FLOOR_HALF_LIFE_S: f32 = 8.0;
/// High-pass corner: rumble and DC offset carry no whisper.
const HIGHPASS_HZ: f32 = 150.0;

/// One frame's level and verdict.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyFrame {
    /// High-passed RMS level in dBFS (`f32::NEG_INFINITY` for silence).
    pub level_db: f32,
    pub active: bool,
    /// The frame counts toward the floor: not digital silence or a device
    /// ramping in. Only counted frames can ever be active.
    pub counted: bool,
}

/// Frame-by-frame activity against the noise floor of the recording so far.
/// The floor is a low quantile of the non-silent frames heard, the current
/// one included and recent ones weighing most, so a steady noise of any
/// loudness becomes its own floor and stops counting as activity.
pub struct EnergyDetector {
    sample_rate: u32,
    histogram: [f32; BINS],
    weight: f32,
    heard: u32,
    alpha: f32,
    prev_in: f32,
    prev_out: f32,
}

impl EnergyDetector {
    pub fn new(sample_rate: u32) -> Self {
        let rc = 1.0 / (2.0 * std::f32::consts::PI * HIGHPASS_HZ);
        let dt = 1.0 / sample_rate as f32;
        Self {
            sample_rate,
            histogram: [0.0; BINS],
            weight: 0.0,
            heard: 0,
            alpha: rc / (rc + dt),
            prev_in: 0.0,
            prev_out: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.histogram = [0.0; BINS];
        self.weight = 0.0;
        self.heard = 0;
        self.prev_in = 0.0;
        self.prev_out = 0.0;
    }

    /// The noise floor in dBFS, once the floor rests on enough frames.
    pub fn floor_db(&self) -> Option<f32> {
        if self.heard < MIN_FLOOR_FRAMES {
            return None;
        }
        let target = self.weight * FLOOR_QUANTILE + 1.0;
        let mut seen = 0.0;
        for (bin, &count) in self.histogram.iter().enumerate() {
            seen += count;
            if seen >= target {
                return Some(MIN_DB + (bin as f32 + 0.5) * BIN_DB);
            }
        }
        None
    }

    /// Feeds one frame of audio, in order.
    pub fn push(&mut self, frame: &[f32]) -> EnergyFrame {
        let level_db = self.level_db(frame);
        if level_db <= SILENCE_DB
            || longest_zero_run(frame) as f32 > frame.len() as f32 * MAX_ZERO_RUN_SHARE
        {
            return EnergyFrame {
                level_db,
                active: false,
                counted: false,
            };
        }
        let seconds = frame.len() as f32 / self.sample_rate as f32;
        let decay = 0.5f32.powf(seconds / FLOOR_HALF_LIFE_S);
        self.histogram.iter_mut().for_each(|count| *count *= decay);
        self.weight *= decay;
        let bin = (((level_db - MIN_DB) / BIN_DB) as usize).min(BINS - 1);
        self.histogram[bin] += 1.0;
        self.weight += 1.0;
        self.heard += 1;
        let active = self
            .floor_db()
            .is_some_and(|floor| level_db > floor + MARGIN_DB);
        EnergyFrame {
            level_db,
            active,
            counted: true,
        }
    }

    fn level_db(&mut self, frame: &[f32]) -> f32 {
        if frame.is_empty() {
            return f32::NEG_INFINITY;
        }
        let mut sum = 0.0f64;
        for &x in frame {
            let y = self.alpha * (self.prev_out + x - self.prev_in);
            self.prev_in = x;
            self.prev_out = y;
            sum += (y as f64) * (y as f64);
        }
        let rms = (sum / frame.len() as f64).sqrt();
        if rms > 0.0 {
            20.0 * rms.log10() as f32
        } else {
            f32::NEG_INFINITY
        }
    }
}

fn longest_zero_run(frame: &[f32]) -> usize {
    let (mut longest, mut run) = (0, 0);
    for &x in frame {
        run = if x == 0.0 { run + 1 } else { 0 };
        longest = longest.max(run);
    }
    longest
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: usize = 512;

    /// Deterministic white-ish noise at roughly `rms`.
    fn noise(len: usize, rms: f32, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).max(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                // Uniform in [-1, 1) has RMS 1/sqrt(3).
                ((state as f32 / u32::MAX as f32) * 2.0 - 1.0) * rms * 3f32.sqrt()
            })
            .collect()
    }

    fn db(x: f32) -> f32 {
        10f32.powf(x / 20.0)
    }

    fn active_frames(detector: &mut EnergyDetector, pcm: &[f32]) -> Vec<bool> {
        pcm.chunks(FRAME).map(|f| detector.push(f).active).collect()
    }

    #[test]
    fn digital_silence_is_never_active() {
        let mut d = EnergyDetector::new(16_000);
        assert!(active_frames(&mut d, &vec![0.0; FRAME * 50])
            .iter()
            .all(|a| !a));
        assert_eq!(d.floor_db(), None);
    }

    #[test]
    fn nothing_is_active_until_the_floor_rests_on_ten_frames() {
        let mut d = EnergyDetector::new(16_000);
        let mut pcm = noise(FRAME * 9, db(-70.0), 1);
        pcm.extend(noise(FRAME * 30, db(-30.0), 2));
        let active = active_frames(&mut d, &pcm);
        assert!(active[..9].iter().all(|a| !a));
        // The tenth frame is the first one judged.
        assert!(active[9]);
    }

    #[test]
    fn one_quiet_first_frame_does_not_make_room_noise_active() {
        let mut d = EnergyDetector::new(16_000);
        let mut pcm = noise(FRAME, db(-85.0), 1);
        pcm.extend(noise(FRAME * 60, db(-60.0), 2));
        assert!(active_frames(&mut d, &pcm).iter().all(|a| !a));
    }

    #[test]
    fn partly_zero_frames_stay_out_of_the_floor() {
        let mut d = EnergyDetector::new(16_000);
        let mut ramp = noise(FRAME, db(-90.0), 1);
        ramp[..FRAME / 2].fill(0.0);
        for _ in 0..5 {
            assert!(!d.push(&ramp).active);
        }
        assert!(active_frames(&mut d, &noise(FRAME * 40, db(-60.0), 2))
            .iter()
            .all(|a| !a));
    }

    #[test]
    fn the_floor_follows_a_noise_that_starts_later() {
        let mut d = EnergyDetector::new(16_000);
        active_frames(&mut d, &noise(FRAME * 31, db(-70.0), 1));
        // 12 s of fan, 12 dB above the room.
        let active = active_frames(&mut d, &noise(FRAME * 375, db(-58.0), 2));
        let still_active = active.iter().filter(|&&a| a).count();
        // It counts for about 6 s, until the room's weight decays below the
        // floor's quantile, and never again after.
        assert!(still_active < 200, "fan active for {still_active} frames");
        assert!(active[250..].iter().all(|a| !a));
    }

    #[test]
    fn steady_noise_is_its_own_floor_at_any_level() {
        for level in [-80.0, -60.0, -30.0] {
            let mut d = EnergyDetector::new(16_000);
            let active = active_frames(&mut d, &noise(FRAME * 100, db(level), 3));
            assert!(
                active.iter().all(|a| !a),
                "noise at {level} dBFS was active"
            );
            let floor = d.floor_db().unwrap();
            assert!((floor - level).abs() < 3.0, "floor {floor} for {level}");
        }
    }

    #[test]
    fn quiet_sound_well_above_the_floor_is_active() {
        let mut d = EnergyDetector::new(16_000);
        let mut pcm = noise(FRAME * 20, db(-70.0), 1);
        // A "whisper": broadband, 25 dB above the hiss, -45 dBFS.
        pcm.extend(noise(FRAME * 20, db(-45.0), 2));
        pcm.extend(noise(FRAME * 20, db(-70.0), 4));
        let active = active_frames(&mut d, &pcm);
        assert!(active[..20].iter().all(|a| !a));
        assert!(active[20..40].iter().all(|&a| a));
        assert!(active[40..].iter().all(|a| !a));
    }
}
