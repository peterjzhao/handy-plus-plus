//! Files kept beside a dictation's recording: the speech gate's numbers as a
//! JSON sidecar, and the recordings the gate found no speech in.
//!
//! A dropped recording is the whole press, saved under `dropped/` with no
//! history entry, so a whisper the gate missed can still be heard and scored.
//! The sidecar holds numbers only: no transcript, no screen text, no audio.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::Context;
use chrono::{DateTime, Local, SecondsFormat};
use log::{debug, warn};
use serde::Serialize;

use crate::audio_toolkit::audio::{GateReport, GateVerdict};

/// Where dropped recordings go, inside the recordings folder.
pub const DROPPED_DIR: &str = "dropped";
/// Dropped recordings kept; the oldest go first.
pub const MAX_DROPPED: usize = 300;
/// A shorter press is a tap, not a dictation, and is not kept.
pub const MIN_DROPPED_MS: u64 = 300;

#[derive(Serialize)]
struct Sidecar<'a> {
    #[serde(flatten)]
    gate: &'a GateReport,
    model_id: Option<&'a str>,
    saved_at: String,
}

/// The sidecar beside `wav`: the same name with `.json`.
pub fn sidecar_path(wav: &Path) -> PathBuf {
    wav.with_extension("json")
}

/// The sidecar's JSON for a recording saved at `saved_at`.
pub fn sidecar_json(
    report: &GateReport,
    model_id: Option<&str>,
    saved_at: DateTime<Local>,
) -> serde_json::Result<String> {
    serde_json::to_string_pretty(&Sidecar {
        gate: report,
        model_id,
        saved_at: saved_at.to_rfc3339_opts(SecondsFormat::Secs, false),
    })
}

/// Writes the sidecar beside `wav`.
pub fn write_sidecar(
    wav: &Path,
    report: &GateReport,
    model_id: Option<&str>,
) -> anyhow::Result<()> {
    let json = sidecar_json(report, model_id, Local::now())?;
    let path = sidecar_path(wav);
    fs::write(&path, json).with_context(|| format!("writing {}", path.display()))
}

/// Writes the sidecar beside `wav`, logging a failure: it never fails a
/// dictation.
pub fn write_sidecar_or_warn(wav: &Path, report: &GateReport, model_id: Option<&str>) {
    if let Err(e) = write_sidecar(wav, report, model_id) {
        warn!("Could not save the recording's gate numbers: {e:#}");
    }
}

/// Saves a recording the gate found no speech in to `dropped/`, with its
/// sidecar, then trims the folder to the newest `MAX_DROPPED`. Does nothing
/// for a recording with speech or one under `MIN_DROPPED_MS`. Returns the
/// WAV's path when it saved one.
pub fn save_dropped(
    recordings_dir: &Path,
    ungated: &[f32],
    report: &GateReport,
    model_id: Option<&str>,
    unix_seconds: i64,
) -> anyhow::Result<Option<PathBuf>> {
    if report.verdict != GateVerdict::NoSpeech || report.duration_ms < MIN_DROPPED_MS {
        return Ok(None);
    }
    let dir = recordings_dir.join(DROPPED_DIR);
    fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let wav = free_name(&dir, unix_seconds);
    crate::audio_toolkit::save_wav_file(&wav, ungated)
        .with_context(|| format!("writing {}", wav.display()))?;
    write_sidecar_or_warn(&wav, report, model_id);
    if let Err(e) = prune_dropped(&dir, MAX_DROPPED) {
        warn!("Could not trim the dropped recordings: {e}");
    }
    Ok(Some(wav))
}

/// `handy-<seconds>.wav`, or `handy-<seconds>-<n>.wav` if two presses land
/// in the same second.
fn free_name(dir: &Path, unix_seconds: i64) -> PathBuf {
    let mut path = dir.join(format!("handy-{unix_seconds}.wav"));
    let mut n = 1;
    while path.exists() {
        path = dir.join(format!("handy-{unix_seconds}-{n}.wav"));
        n += 1;
    }
    path
}

/// Orders a dropped recording's file name by when it was saved; `None` for a
/// file that is not one.
fn dropped_order(file_name: &str) -> Option<(i64, u32)> {
    let stem = file_name.strip_prefix("handy-")?.strip_suffix(".wav")?;
    match stem.split_once('-') {
        Some((seconds, n)) => Some((seconds.parse().ok()?, n.parse().ok()?)),
        None => Some((stem.parse().ok()?, 0)),
    }
}

/// Deletes the oldest dropped recordings and their sidecars beyond `keep`.
/// Other files are left alone. Returns how many recordings were deleted.
pub fn prune_dropped(dir: &Path, keep: usize) -> io::Result<usize> {
    let mut recordings: Vec<((i64, u32), PathBuf)> = fs::read_dir(dir)?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            let order = dropped_order(entry.file_name().to_str()?)?;
            Some((order, entry.path()))
        })
        .collect();
    if recordings.len() <= keep {
        return Ok(0);
    }
    recordings.sort_by_key(|(order, _)| *order);
    let excess = recordings.len() - keep;
    for (_, wav) in &recordings[..excess] {
        remove_recording(wav)?;
        debug!("Deleted old dropped recording {}", wav.display());
    }
    Ok(excess)
}

/// Deletes a recording and, for a WAV, its sidecar if there is one. The
/// recording's own result is returned; a sidecar that can't be deleted is
/// logged.
pub fn remove_recording(path: &Path) -> io::Result<()> {
    fs::remove_file(path)?;
    let is_wav = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"));
    if is_wav {
        let sidecar = sidecar_path(path);
        match fs::remove_file(&sidecar) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => warn!("Failed to delete {}: {e}", sidecar.display()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_toolkit::audio::GateReport;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("handy-saved-audio-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn no_speech(duration_ms: u64) -> GateReport {
        GateReport {
            verdict: GateVerdict::NoSpeech,
            duration_ms,
            frames: Some(duration_ms as usize * 16 / 512),
            vad_enabled: true,
            ..GateReport::default()
        }
    }

    fn silence(ms: usize) -> Vec<f32> {
        vec![0.0; ms * 16]
    }

    #[test]
    fn a_no_speech_recording_over_300_ms_is_saved_with_its_sidecar() {
        let dir = temp_dir("saved");
        let wav = save_dropped(&dir, &silence(400), &no_speech(400), Some("m"), 1_000)
            .unwrap()
            .unwrap();
        assert_eq!(wav, dir.join(DROPPED_DIR).join("handy-1000.wav"));
        assert_eq!(
            crate::audio_toolkit::read_wav_samples(&wav).unwrap().len(),
            400 * 16
        );
        let sidecar: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(sidecar_path(&wav)).unwrap()).unwrap();
        assert_eq!(sidecar["verdict"], "no_speech");
        assert_eq!(sidecar["model_id"], "m");
        // A second press in the same second gets its own name.
        let second = save_dropped(&dir, &silence(400), &no_speech(400), None, 1_000)
            .unwrap()
            .unwrap();
        assert_eq!(second, dir.join(DROPPED_DIR).join("handy-1000-1.wav"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_press_under_300_ms_or_with_speech_is_not_saved() {
        let dir = temp_dir("skipped");
        let short = save_dropped(&dir, &silence(299), &no_speech(299), None, 1).unwrap();
        assert!(short.is_none());
        let speech = GateReport {
            verdict: GateVerdict::Speech,
            ..no_speech(2_000)
        };
        assert!(save_dropped(&dir, &silence(2_000), &speech, None, 2)
            .unwrap()
            .is_none());
        assert!(!dir.join(DROPPED_DIR).exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_cap_removes_the_oldest_recording_and_its_sidecar() {
        let dir = temp_dir("cap");
        let dropped = dir.join(DROPPED_DIR);
        fs::create_dir_all(&dropped).unwrap();
        // Out of order on purpose; another file the trim must leave alone.
        for name in ["handy-300", "handy-100", "handy-200", "handy-200-1"] {
            fs::write(dropped.join(format!("{name}.wav")), b"").unwrap();
            fs::write(dropped.join(format!("{name}.json")), b"{}").unwrap();
        }
        fs::write(dropped.join("notes.wav"), b"").unwrap();

        assert_eq!(prune_dropped(&dropped, 2).unwrap(), 2);
        let mut left: Vec<String> = fs::read_dir(&dropped)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(
            left,
            [
                "handy-200-1.json",
                "handy-200-1.wav",
                "handy-300.json",
                "handy-300.wav",
                "notes.wav"
            ]
        );
        assert_eq!(prune_dropped(&dropped, 2).unwrap(), 0);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn saving_past_the_cap_keeps_the_newest() {
        let dir = temp_dir("save-cap");
        let dropped = dir.join(DROPPED_DIR);
        fs::create_dir_all(&dropped).unwrap();
        for seconds in 1..=MAX_DROPPED as i64 {
            fs::write(dropped.join(format!("handy-{seconds}.wav")), b"").unwrap();
        }
        save_dropped(&dir, &silence(400), &no_speech(400), None, 10_000)
            .unwrap()
            .unwrap();
        let wavs = fs::read_dir(&dropped)
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .path()
                    .extension()
                    .is_some_and(|x| x == "wav")
            })
            .count();
        assert_eq!(wavs, MAX_DROPPED);
        assert!(!dropped.join("handy-1.wav").exists());
        assert!(dropped.join("handy-10000.wav").exists());
        assert!(dropped.join("handy-10000.json").exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_sidecar_writes_every_field_with_nulls_for_missing_numbers() {
        let saved_at = DateTime::parse_from_rfc3339("2026-12-08T10:00:00+01:00")
            .unwrap()
            .with_timezone(&Local);
        let json = sidecar_json(&GateReport::ungated(16_000), None, saved_at).unwrap();
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        let fields = [
            "verdict",
            "duration_ms",
            "frames",
            "silero_kept_frames",
            "energy_active_frames",
            "longest_energy_run_ms",
            "pauses_cut_ms",
            "floor_db",
            "speech_level_db",
            "sent_ms",
            "gain_db",
            "silero_kept_nothing",
            "vad_enabled",
            "overflowed_cap",
            "pre_roll_ms",
            "mic_start_ms",
            "model_id",
            "saved_at",
        ];
        assert_eq!(value.as_object().unwrap().len(), fields.len());
        // Written in this order.
        let at: Vec<usize> = fields
            .iter()
            .map(|f| json.find(&format!("\"{f}\":")).unwrap())
            .collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{json}");
        assert_eq!(value["verdict"], "ungated");
        assert_eq!(value["duration_ms"], 1000);
        assert_eq!(value["sent_ms"], 1000);
        assert_eq!(value["vad_enabled"], false);
        assert_eq!(value["pre_roll_ms"], 0);
        for null in [
            "frames",
            "silero_kept_frames",
            "energy_active_frames",
            "longest_energy_run_ms",
            "pauses_cut_ms",
            "floor_db",
            "speech_level_db",
            "mic_start_ms",
            "model_id",
        ] {
            assert!(value[null].is_null(), "{null} should be null");
        }
        let at = DateTime::parse_from_rfc3339(value["saved_at"].as_str().unwrap()).unwrap();
        assert_eq!(at, saved_at);
    }

    #[test]
    fn removing_a_recording_removes_its_sidecar() {
        let dir = temp_dir("remove");
        let wav = dir.join("handy-5.wav");
        fs::write(&wav, b"").unwrap();
        fs::write(sidecar_path(&wav), b"{}").unwrap();
        remove_recording(&wav).unwrap();
        assert!(!wav.exists());
        assert!(!sidecar_path(&wav).exists());
        // Without a sidecar, as for recordings made before it, still fine.
        fs::write(&wav, b"").unwrap();
        remove_recording(&wav).unwrap();
        // A file that is not a WAV never takes a JSON of the same name.
        let other = dir.join("talk.mp3");
        fs::write(&other, b"").unwrap();
        fs::write(dir.join("talk.json"), b"{}").unwrap();
        remove_recording(&other).unwrap();
        assert!(dir.join("talk.json").exists());
        fs::remove_dir_all(&dir).unwrap();
    }
}
