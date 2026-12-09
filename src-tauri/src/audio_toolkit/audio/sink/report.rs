//! One recording's speech-gate numbers: what the log line says and what is
//! saved beside the recording, from one place.

use serde::Serialize;

use super::gate::GateResult;

const SAMPLE_RATE: u64 = 16_000;

/// What the gate decided for a recording.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GateVerdict {
    /// The gate found speech; the model got the gated audio.
    Speech,
    /// The gate found none; the recording yields nothing.
    NoSpeech,
    /// VAD is off: everything went to the model.
    #[default]
    Ungated,
}

/// A recording's gate numbers. Numbers the gate never measured (VAD off, or
/// nothing rose above the floor) are `None`, written as null.
#[derive(Debug, Default, Clone, PartialEq, Serialize)]
pub struct GateReport {
    pub verdict: GateVerdict,
    /// The whole recording, before gating.
    pub duration_ms: u64,
    /// Detector frames in, the last partial one counted.
    pub frames: Option<usize>,
    /// Frames Silero's smoothing kept.
    pub silero_kept_frames: Option<usize>,
    /// Frames the energy detector found active.
    pub energy_active_frames: Option<usize>,
    /// The longest run of energy activity, short gaps bridged.
    pub longest_energy_run_ms: Option<u64>,
    /// Audio left out of shortened pauses.
    pub pauses_cut_ms: Option<u64>,
    /// The recording's noise floor, dBFS.
    pub floor_db: Option<f32>,
    /// Median level of the energy-active frames, dBFS.
    pub speech_level_db: Option<f32>,
    /// Audio sent to the model, before short-recording padding.
    pub sent_ms: u64,
    /// Gain applied to what was sent; 0 for none.
    pub gain_db: f32,
    /// The gate ran and Silero kept no frame: any speech was energy alone.
    pub silero_kept_nothing: bool,
    pub vad_enabled: bool,
    /// The recording outgrew the ungated cap and fell back to Silero alone.
    pub overflowed_cap: bool,
    /// Always-on audio from before the key press that the recording began
    /// with (part of `duration_ms`); 0 for none.
    pub pre_roll_ms: u64,
    /// From when the recording was requested to the first audio it got. The
    /// request comes after the press is handled (model start, tray,
    /// overlay), so this is not measured from the key edge. `None` for a
    /// replayed recording, or when no audio came.
    pub mic_start_ms: Option<u64>,
}

pub(super) fn samples_ms(samples: usize) -> u64 {
    samples as u64 * 1000 / SAMPLE_RATE
}

impl GateReport {
    /// A recording with VAD off: all `samples` went to the model.
    pub fn ungated(samples: usize) -> Self {
        Self {
            verdict: GateVerdict::Ungated,
            duration_ms: samples_ms(samples),
            sent_ms: samples_ms(samples),
            ..Self::default()
        }
    }

    /// A gated recording: `frame` samples per detector frame, `sent` samples
    /// to the model, `gain` applied to them.
    pub fn gated(result: &GateResult, frame: usize, sent: usize, gain: f32) -> Self {
        let stats = &result.stats;
        let frames_ms = |frames: usize| samples_ms(frames * frame);
        Self {
            verdict: if result.speech {
                GateVerdict::Speech
            } else {
                GateVerdict::NoSpeech
            },
            duration_ms: samples_ms(stats.samples_in),
            frames: Some(stats.frames_in),
            silero_kept_frames: Some(stats.silero_frames),
            energy_active_frames: Some(stats.energy_frames),
            longest_energy_run_ms: Some(frames_ms(stats.longest_energy_run)),
            pauses_cut_ms: Some(frames_ms(stats.pause_frames_cut)),
            floor_db: result.floor_db,
            speech_level_db: result.speech_level_db,
            sent_ms: samples_ms(sent),
            gain_db: 20.0 * gain.log10(),
            silero_kept_nothing: stats.silero_frames == 0,
            vad_enabled: true,
            overflowed_cap: stats.overflowed,
            ..Self::default()
        }
    }

    /// The per-recording "Speech gate:" info line.
    pub fn log(&self) {
        let opt = |n: Option<usize>| n.map_or("none".to_string(), |n| n.to_string());
        let db = |db: Option<f32>| db.map_or("none".to_string(), |db| format!("{db:.0} dBFS"));
        log::info!(
            "Speech gate: {:?}, {} frames in ({} ms), Silero kept {}, energy active {} (longest run {} ms), pauses cut {} ms, floor {}, speech level {}, sent {} ms, gain {:.1} dB, pre-roll {} ms, mic start {}{}",
            self.verdict,
            opt(self.frames),
            self.duration_ms,
            opt(self.silero_kept_frames),
            opt(self.energy_active_frames),
            self.longest_energy_run_ms.unwrap_or(0),
            self.pauses_cut_ms.unwrap_or(0),
            db(self.floor_db),
            db(self.speech_level_db),
            self.sent_ms,
            self.gain_db,
            self.pre_roll_ms,
            self.mic_start_ms
                .map_or("none".to_string(), |ms| format!("{ms} ms")),
            if self.overflowed_cap {
                ", past the ungated cap"
            } else {
                ""
            }
        );
    }
}
