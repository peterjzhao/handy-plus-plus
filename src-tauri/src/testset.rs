//! `--export-testset`: writes the dictations the user reviewed in History,
//! with their recordings, as a test set for scoring speech models. With
//! `--observed`, also the unreviewed ones with an edit the correction watch
//! saved, as training pairs.
//!
//! Runs without Tauri and opens the history database read-only, so it works
//! while Handy is running. It prints counts only, never dictated text.

use anyhow::{anyhow, bail, Context, Result};
use rusqlite::{Connection, OpenFlags, Row};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::managers::history::HistoryManager;

/// The columns the export reads; one missing from an older database reads
/// as null.
const COLUMNS: &[&str] = &[
    "id",
    "file_name",
    "timestamp",
    "transcription_text",
    "language",
    "context_json",
    "raw_text",
    "final_text",
    "corrected_text",
    "reviewed_at",
    "observed_text",
    "observed_verdict",
];

#[derive(Debug, Clone, Copy, Default)]
pub struct ExportOptions {
    /// Every row with a recording, not only reviewed ones.
    pub all: bool,
    /// Write into a directory that isn't empty.
    pub force: bool,
    /// Also the unreviewed rows with an edit the correction watch saved.
    pub observed: bool,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ExportSummary {
    pub exported: usize,
    pub skipped_not_reviewed: usize,
    pub skipped_missing_wav: usize,
    /// With `--force`: recordings an earlier export left that this one
    /// doesn't list.
    pub removed_stale_wavs: usize,
    /// Rows exported with an edit the correction watch saved.
    pub with_observed: usize,
}

struct HistoryRow {
    id: i64,
    file_name: Option<String>,
    timestamp: Option<i64>,
    transcription_text: Option<String>,
    language: Option<String>,
    context_json: Option<String>,
    raw_text: Option<String>,
    final_text: Option<String>,
    corrected_text: Option<String>,
    reviewed_at: Option<i64>,
    observed_text: Option<String>,
    observed_verdict: Option<String>,
}

impl HistoryRow {
    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            id: row.get("id")?,
            file_name: row.get("file_name")?,
            timestamp: row.get("timestamp")?,
            transcription_text: row.get("transcription_text")?,
            language: row.get("language")?,
            context_json: row.get("context_json")?,
            raw_text: row.get("raw_text")?,
            final_text: row.get("final_text")?,
            corrected_text: row.get("corrected_text")?,
            reviewed_at: row.get("reviewed_at")?,
            observed_text: row.get("observed_text")?,
            observed_verdict: row.get("observed_verdict")?,
        })
    }

    /// The manifest line for this row, whose recording is at `wav`.
    fn manifest_line(&self, wav: &Path) -> Value {
        let pasted_text = self
            .final_text
            .clone()
            .or_else(|| self.transcription_text.clone());
        let reviewed = self.reviewed_at.is_some();
        let corrected_text = if reviewed {
            self.corrected_text.clone().or_else(|| pasted_text.clone())
        } else {
            None
        };
        let context = self
            .context_json
            .as_deref()
            .and_then(|text| serde_json::from_str::<Value>(text).ok())
            .filter(Value::is_object);
        let terms: Vec<Value> = context
            .as_ref()
            .and_then(|c| c.pointer("/asr/vocabulary"))
            .and_then(Value::as_array)
            .map(|terms| terms.iter().filter(|t| t.is_string()).cloned().collect())
            .unwrap_or_default();
        let gate = fs::read_to_string(crate::saved_audio::sidecar_path(wav))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .filter(Value::is_object);

        json!({
            "id": self.id,
            "wav": format!("wav/{}.wav", self.id),
            "timestamp": self.timestamp,
            "language": self.language,
            "raw_text": self.raw_text,
            "pasted_text": pasted_text,
            "corrected_text": corrected_text,
            "reviewed": reviewed,
            "observed_text": self.observed_text,
            "observed_verdict": self.observed_verdict,
            "terms": terms,
            "context": context,
            "gate": gate,
        })
    }
}

/// Opens the history database without being able to change it.
fn open_read_only(db_path: &Path) -> Result<Connection> {
    if !db_path.is_file() {
        bail!("no history database at {}", db_path.display());
    }
    let conn = Connection::open_with_flags(
        db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .with_context(|| format!("cannot open {}", db_path.display()))?;
    // The running app may be writing a dictation; wait for it.
    conn.busy_timeout(Duration::from_secs(10))?;
    Ok(conn)
}

/// Whether `dir` is missing or holds nothing but Finder's `.DS_Store`.
fn is_empty_or_missing(dir: &Path) -> Result<bool> {
    match fs::read_dir(dir) {
        Ok(entries) => {
            for entry in entries {
                if entry?.file_name() != ".DS_Store" {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotADirectory => {
            bail!("{} is not a directory", dir.display())
        }
        Err(e) => Err(e).with_context(|| format!("cannot read {}", dir.display())),
    }
}

/// The rows to export, oldest first, and how many unreviewed rows were left
/// unread. One short read, so a running Handy is never kept waiting.
/// `observed`: unreviewed rows with a saved edit are read too.
fn read_rows(db_path: &Path, all: bool, observed: bool) -> Result<(Vec<HistoryRow>, usize)> {
    let mut conn = open_read_only(db_path)?;
    let tx = conn.transaction()?;
    let mut select = Vec::with_capacity(COLUMNS.len());
    for column in COLUMNS {
        if HistoryManager::has_column(&tx, column)? {
            select.push((*column).to_string());
        } else {
            select.push(format!("NULL AS {column}"));
        }
    }
    let reviewable = HistoryManager::has_column(&tx, "reviewed_at")?;
    let wanted = if observed && HistoryManager::has_column(&tx, "observed_text")? {
        "reviewed_at IS NOT NULL OR observed_text IS NOT NULL"
    } else {
        "reviewed_at IS NOT NULL"
    };
    let (filter, unread) = match (all, reviewable) {
        (true, _) => (String::new(), 0),
        (false, true) => (
            format!("WHERE {wanted}"),
            tx.query_row(
                &format!("SELECT COUNT(*) FROM transcription_history WHERE NOT ({wanted})"),
                [],
                |row| row.get::<_, i64>(0),
            )?,
        ),
        (false, false) => (
            "WHERE 0".to_string(),
            tx.query_row("SELECT COUNT(*) FROM transcription_history", [], |row| {
                row.get::<_, i64>(0)
            })?,
        ),
    };
    let rows = tx
        .prepare(&format!(
            "SELECT {} FROM transcription_history {filter} ORDER BY id ASC",
            select.join(", ")
        ))?
        .query_map([], HistoryRow::read)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    tx.commit()?;
    Ok((rows, unread as usize))
}

/// Copies each row's recording into `wav_dir` and writes its line to
/// `manifest`. Returns the ids exported.
fn write_rows(
    rows: &[HistoryRow],
    recordings_dir: &Path,
    wav_dir: &Path,
    manifest: &Path,
    summary: &mut ExportSummary,
) -> Result<HashSet<i64>> {
    let mut writer = BufWriter::new(
        File::create(manifest).with_context(|| format!("cannot create {}", manifest.display()))?,
    );
    let mut exported = HashSet::new();
    for row in rows {
        let wav = match row.file_name.as_deref().filter(|name| !name.is_empty()) {
            Some(name) => recordings_dir.join(name),
            None => {
                summary.skipped_missing_wav += 1;
                continue;
            }
        };
        if !wav.is_file() {
            summary.skipped_missing_wav += 1;
            continue;
        }
        let copy = wav_dir.join(format!("{}.wav", row.id));
        fs::copy(&wav, &copy).with_context(|| format!("cannot copy recording {}", row.id))?;
        serde_json::to_writer(&mut writer, &row.manifest_line(&wav))?;
        writer.write_all(b"\n")?;
        exported.insert(row.id);
        summary.exported += 1;
        if row.observed_text.is_some() {
            summary.with_observed += 1;
        }
    }
    writer.flush()?;
    writer
        .into_inner()
        .map_err(|e| e.into_error())?
        .sync_all()?;
    Ok(exported)
}

/// Removes `<digits>.wav` files in `wav_dir` that aren't in `exported`, left
/// by an earlier export. Anything else is left alone.
fn remove_stale_wavs(wav_dir: &Path, exported: &HashSet<i64>) -> Result<usize> {
    let mut removed = 0;
    for entry in fs::read_dir(wav_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(id) = name
            .to_str()
            .and_then(|name| name.strip_suffix(".wav"))
            .filter(|stem| !stem.is_empty() && stem.bytes().all(|b| b.is_ascii_digit()))
        else {
            continue;
        };
        let listed = id.parse::<i64>().is_ok_and(|id| exported.contains(&id));
        if !listed && entry.file_type()?.is_file() {
            fs::remove_file(entry.path())?;
            removed += 1;
        }
    }
    Ok(removed)
}

/// Writes the test set from the database at `db_path`, whose recordings are
/// in `recordings_dir`, to `out`. The manifest appears only when the whole
/// export succeeded.
pub fn export(
    db_path: &Path,
    recordings_dir: &Path,
    out: &Path,
    options: ExportOptions,
) -> Result<ExportSummary> {
    if out.exists() && !out.is_dir() {
        bail!("{} is not a directory", out.display());
    }
    if !options.force && !is_empty_or_missing(out)? {
        bail!(
            "{} is not empty; pass --force to write into it",
            out.display()
        );
    }

    let (rows, unread) = read_rows(db_path, options.all, options.observed)?;
    let mut summary = ExportSummary {
        skipped_not_reviewed: unread,
        ..ExportSummary::default()
    };

    let wav_dir = out.join("wav");
    fs::create_dir_all(&wav_dir).with_context(|| format!("cannot create {}", wav_dir.display()))?;
    let manifest = out.join("manifest.jsonl");
    // An earlier manifest no longer matches the recordings this run replaces.
    match fs::remove_file(&manifest) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(e).with_context(|| format!("cannot replace {}", manifest.display()))
        }
        _ => {}
    }
    let partial = out.join("manifest.jsonl.partial");
    let exported = match write_rows(&rows, recordings_dir, &wav_dir, &partial, &mut summary) {
        Ok(exported) => exported,
        Err(e) => {
            let _ = fs::remove_file(&partial);
            return Err(e);
        }
    };
    if let Err(e) = fs::rename(&partial, &manifest) {
        let _ = fs::remove_file(&partial);
        return Err(e).with_context(|| format!("cannot create {}", manifest.display()));
    }
    if options.force {
        summary.removed_stale_wavs = remove_stale_wavs(&wav_dir, &exported)?;
    }
    Ok(summary)
}

/// The data folder Handy uses when not portable, without a running app:
/// the platform's data folder plus the bundle identifier, as Tauri's
/// `app_data_dir`.
fn default_data_dir() -> Result<PathBuf> {
    let config: Value = serde_json::from_str(include_str!("../tauri.conf.json"))?;
    let identifier = config["identifier"]
        .as_str()
        .ok_or_else(|| anyhow!("tauri.conf.json has no identifier"))?;
    Ok(platform_data_dir()?.join(identifier))
}

#[cfg(target_os = "macos")]
fn platform_data_dir() -> Result<PathBuf> {
    let home = std::env::var_os("HOME").ok_or_else(|| anyhow!("HOME is not set"))?;
    Ok(PathBuf::from(home).join("Library/Application Support"))
}

#[cfg(target_os = "windows")]
fn platform_data_dir() -> Result<PathBuf> {
    std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("APPDATA is not set"))
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn platform_data_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from) {
        if dir.is_absolute() {
            return Ok(dir);
        }
    }
    let home = std::env::var_os("HOME").ok_or_else(|| anyhow!("HOME is not set"))?;
    Ok(PathBuf::from(home).join(".local/share"))
}

/// `--export-testset`: exports from this install's data folder and returns
/// the exit code.
pub fn run_cli(out: &Path, options: ExportOptions) -> i32 {
    let data_dir = match crate::portable::data_dir() {
        Some(dir) => dir.clone(),
        None => match default_data_dir() {
            Ok(dir) => dir,
            Err(e) => {
                eprintln!("error: {e:#}");
                return 1;
            }
        },
    };
    match export(
        &data_dir.join("history.db"),
        &data_dir.join("recordings"),
        out,
        options,
    ) {
        Ok(summary) => {
            println!(
                "exported {} rows to {} ({} with a saved edit)",
                summary.exported,
                out.display(),
                summary.with_observed
            );
            println!(
                "skipped {} not reviewed, {} with no recording",
                summary.skipped_not_reviewed, summary.skipped_missing_wav
            );
            if summary.removed_stale_wavs > 0 {
                println!(
                    "removed {} recordings from an earlier export",
                    summary.removed_stale_wavs
                );
            }
            0
        }
        Err(e) => {
            eprintln!("error: {e:#}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::params;

    struct Fixture {
        _dir: tempfile::TempDir,
        db: PathBuf,
        recordings: PathBuf,
        out: PathBuf,
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let recordings = dir.path().join("recordings");
        fs::create_dir_all(&recordings).unwrap();
        Fixture {
            db: dir.path().join("history.db"),
            out: dir.path().join("out"),
            recordings,
            _dir: dir,
        }
    }

    fn insert(conn: &Connection, file_name: &str, text: &str) -> i64 {
        conn.execute(
            "INSERT INTO transcription_history (file_name, timestamp, title, transcription_text)
             VALUES (?1, 1765000000, 't', ?2)",
            params![file_name, text],
        )
        .unwrap();
        conn.last_insert_rowid()
    }

    fn manifest(out: &Path) -> Vec<Value> {
        fs::read_to_string(out.join("manifest.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn exports_reviewed_rows_with_their_recordings() {
        let f = fixture();
        let mut conn = Connection::open(&f.db).unwrap();
        HistoryManager::apply_migrations(&mut conn).unwrap();

        // Corrected, with a context, a sidecar and a pasted text.
        let corrected = insert(&conn, "a.wav", "ask jeff");
        conn.execute(
            "UPDATE transcription_history SET raw_text = 'ask jeff', final_text = 'Ask Jeff.',
             corrected_text = 'Ask Jev.', reviewed_at = 5, language = 'en',
             context_json = ?1 WHERE id = ?2",
            params![
                r#"{"context":{"app":"Slack"},"asr":{"vocabulary":["Jev","Supabase"]}}"#,
                corrected
            ],
        )
        .unwrap();
        fs::write(f.recordings.join("a.wav"), b"RIFFa").unwrap();
        fs::write(f.recordings.join("a.json"), br#"{"verdict":"speech"}"#).unwrap();

        // Marked right without editing, no final text, no context or sidecar.
        let right = insert(&conn, "b.wav", "hello");
        conn.execute(
            "UPDATE transcription_history SET reviewed_at = 6 WHERE id = ?1",
            [right],
        )
        .unwrap();
        fs::write(f.recordings.join("b.wav"), b"RIFFb").unwrap();

        // Reviewed, but its recording is gone.
        let gone = insert(&conn, "gone.wav", "lost");
        conn.execute(
            "UPDATE transcription_history SET reviewed_at = 7 WHERE id = ?1",
            [gone],
        )
        .unwrap();

        // Not reviewed.
        insert(&conn, "c.wav", "unreviewed");
        fs::write(f.recordings.join("c.wav"), b"RIFFc").unwrap();
        drop(conn);

        let summary = export(&f.db, &f.recordings, &f.out, ExportOptions::default()).unwrap();
        assert_eq!(
            summary,
            ExportSummary {
                exported: 2,
                skipped_not_reviewed: 1,
                skipped_missing_wav: 1,
                removed_stale_wavs: 0,
                with_observed: 0,
            }
        );
        let lines = manifest(&f.out);
        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[0],
            json!({
                "id": corrected,
                "wav": format!("wav/{corrected}.wav"),
                "timestamp": 1765000000,
                "language": "en",
                "raw_text": "ask jeff",
                "pasted_text": "Ask Jeff.",
                "corrected_text": "Ask Jev.",
                "reviewed": true,
                "observed_text": null,
                "observed_verdict": null,
                "terms": ["Jev", "Supabase"],
                "context": {"context": {"app": "Slack"}, "asr": {"vocabulary": ["Jev", "Supabase"]}},
                "gate": {"verdict": "speech"},
            })
        );
        assert_eq!(lines[1]["pasted_text"], "hello");
        assert_eq!(lines[1]["corrected_text"], "hello");
        assert_eq!(lines[1]["terms"], json!([]));
        assert_eq!(lines[1]["context"], Value::Null);
        assert_eq!(lines[1]["gate"], Value::Null);
        assert_eq!(
            fs::read(f.out.join(format!("wav/{corrected}.wav"))).unwrap(),
            b"RIFFa"
        );
        assert_eq!(
            fs::read(f.out.join(format!("wav/{right}.wav"))).unwrap(),
            b"RIFFb"
        );
        assert_eq!(fs::read_dir(f.out.join("wav")).unwrap().count(), 2);
    }

    #[test]
    fn all_exports_every_row_with_a_recording() {
        let f = fixture();
        let mut conn = Connection::open(&f.db).unwrap();
        HistoryManager::apply_migrations(&mut conn).unwrap();
        let id = insert(&conn, "c.wav", "unreviewed");
        insert(&conn, "gone.wav", "lost");
        fs::write(f.recordings.join("c.wav"), b"RIFFc").unwrap();
        drop(conn);

        let options = ExportOptions {
            all: true,
            force: false,
            observed: false,
        };
        let summary = export(&f.db, &f.recordings, &f.out, options).unwrap();
        assert_eq!(summary.exported, 1);
        assert_eq!(summary.skipped_missing_wav, 1);
        assert_eq!(summary.skipped_not_reviewed, 0);
        let lines = manifest(&f.out);
        assert_eq!(lines[0]["id"], id);
        assert_eq!(lines[0]["reviewed"], false);
        assert_eq!(lines[0]["corrected_text"], Value::Null);
        assert_eq!(lines[0]["pasted_text"], "unreviewed");
    }

    #[test]
    fn refuses_a_non_empty_directory_unless_forced() {
        let f = fixture();
        let mut conn = Connection::open(&f.db).unwrap();
        HistoryManager::apply_migrations(&mut conn).unwrap();
        drop(conn);
        fs::create_dir_all(&f.out).unwrap();
        fs::write(f.out.join("notes.txt"), b"mine").unwrap();

        let err = export(&f.db, &f.recordings, &f.out, ExportOptions::default()).unwrap_err();
        assert!(err.to_string().contains("not empty"));
        assert!(!f.out.join("manifest.jsonl").exists());

        let forced = ExportOptions {
            all: false,
            force: true,
            observed: false,
        };
        export(&f.db, &f.recordings, &f.out, forced).unwrap();
        assert!(f.out.join("manifest.jsonl").exists());
        assert_eq!(fs::read(f.out.join("notes.txt")).unwrap(), b"mine");

        // An empty directory needs no --force.
        let empty = f.out.with_file_name("empty");
        fs::create_dir_all(&empty).unwrap();
        export(&f.db, &f.recordings, &empty, ExportOptions::default()).unwrap();
    }

    #[test]
    fn reads_an_older_database_read_only_without_changing_it() {
        let f = fixture();
        // A database from before corrections: no review columns, no context.
        let conn = Connection::open(&f.db).unwrap();
        conn.execute_batch(
            "CREATE TABLE transcription_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                saved BOOLEAN NOT NULL DEFAULT 0,
                title TEXT NOT NULL,
                transcription_text TEXT NOT NULL
            );",
        )
        .unwrap();
        insert(&conn, "c.wav", "old");
        fs::write(f.recordings.join("c.wav"), b"RIFFc").unwrap();
        drop(conn);
        let before = fs::read(&f.db).unwrap();

        // Read-only on disk too: an export that tried to write would fail.
        let mut permissions = fs::metadata(&f.db).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&f.db, permissions).unwrap();

        let options = ExportOptions {
            all: true,
            force: false,
            observed: false,
        };
        let summary = export(&f.db, &f.recordings, &f.out, options).unwrap();
        assert_eq!(summary.exported, 1);
        let lines = manifest(&f.out);
        assert_eq!(lines[0]["raw_text"], Value::Null);
        assert_eq!(lines[0]["pasted_text"], "old");
        assert_eq!(lines[0]["reviewed"], false);
        assert_eq!(fs::read(&f.db).unwrap(), before);
        assert!(!f.db.with_file_name("history.db-journal").exists());

        // The connection itself refuses writes.
        let conn = open_read_only(&f.db).unwrap();
        assert!(conn
            .execute("UPDATE transcription_history SET saved = 1", [])
            .is_err());
    }

    /// A migrated database at `f.db` with one row per `(file_name, text)`,
    /// each recording written; returns their ids.
    fn database_with(f: &Fixture, rows: &[(&str, &str)]) -> (Connection, Vec<i64>) {
        let mut conn = Connection::open(&f.db).unwrap();
        HistoryManager::apply_migrations(&mut conn).unwrap();
        let ids = rows
            .iter()
            .map(|(file_name, text)| {
                fs::write(f.recordings.join(file_name), b"RIFF").unwrap();
                insert(&conn, file_name, text)
            })
            .collect();
        (conn, ids)
    }

    #[test]
    fn an_empty_correction_exports_as_an_empty_string() {
        let f = fixture();
        let (conn, ids) = database_with(&f, &[("a.wav", "um")]);
        conn.execute(
            "UPDATE transcription_history SET corrected_text = '', reviewed_at = 5 WHERE id = ?1",
            [ids[0]],
        )
        .unwrap();
        drop(conn);
        export(&f.db, &f.recordings, &f.out, ExportOptions::default()).unwrap();
        let lines = manifest(&f.out);
        assert_eq!(lines[0]["corrected_text"], "");
        assert_eq!(lines[0]["reviewed"], true);
        assert_eq!(lines[0]["pasted_text"], "um");
    }

    #[test]
    fn malformed_context_exports_as_null() {
        let f = fixture();
        let (conn, ids) = database_with(&f, &[("a.wav", "x")]);
        conn.execute(
            "UPDATE transcription_history SET context_json = '{not json', reviewed_at = 5 WHERE id = ?1",
            [ids[0]],
        )
        .unwrap();
        drop(conn);
        export(&f.db, &f.recordings, &f.out, ExportOptions::default()).unwrap();
        let lines = manifest(&f.out);
        assert_eq!(lines[0]["context"], Value::Null);
        assert_eq!(lines[0]["terms"], json!([]));
    }

    #[test]
    fn unreviewed_rows_are_counted_but_never_read() {
        let f = fixture();
        let (conn, ids) = database_with(&f, &[("a.wav", "x")]);
        conn.execute(
            "UPDATE transcription_history SET reviewed_at = 5 WHERE id = ?1",
            [ids[0]],
        )
        .unwrap();
        // A row that fails to read as text: reading it would fail the export.
        conn.execute(
            "INSERT INTO transcription_history (file_name, timestamp, title, transcription_text)
             VALUES ('b.wav', 2, 't', x'00ff')",
            [],
        )
        .unwrap();
        drop(conn);

        let summary = export(&f.db, &f.recordings, &f.out, ExportOptions::default()).unwrap();
        assert_eq!(summary.exported, 1);
        assert_eq!(summary.skipped_not_reviewed, 1);
        // With --all it is read, and fails.
        let all = ExportOptions {
            all: true,
            force: true,
            observed: false,
        };
        assert!(export(&f.db, &f.recordings, &f.out, all).is_err());
    }

    #[test]
    fn force_removes_stale_recordings_only() {
        let f = fixture();
        let (conn, ids) = database_with(&f, &[("a.wav", "x")]);
        conn.execute(
            "UPDATE transcription_history SET reviewed_at = 5 WHERE id = ?1",
            [ids[0]],
        )
        .unwrap();
        drop(conn);
        let wav_dir = f.out.join("wav");
        fs::create_dir_all(&wav_dir).unwrap();
        for name in ["7.wav", "keep.wav", "7.wav.bak", "notes.txt"] {
            fs::write(wav_dir.join(name), b"old").unwrap();
        }
        fs::write(f.out.join("notes.txt"), b"mine").unwrap();

        let forced = ExportOptions {
            all: false,
            force: true,
            observed: false,
        };
        let summary = export(&f.db, &f.recordings, &f.out, forced).unwrap();
        assert_eq!(summary.removed_stale_wavs, 1);
        assert!(!wav_dir.join("7.wav").exists());
        assert!(wav_dir.join(format!("{}.wav", ids[0])).exists());
        for name in ["keep.wav", "7.wav.bak", "notes.txt"] {
            assert!(wav_dir.join(name).exists());
        }
        assert!(f.out.join("notes.txt").exists());
    }

    #[test]
    fn a_failed_copy_leaves_no_manifest() {
        let f = fixture();
        let (conn, ids) = database_with(&f, &[("a.wav", "x"), ("b.wav", "y")]);
        conn.execute("UPDATE transcription_history SET reviewed_at = 5", [])
            .unwrap();
        drop(conn);
        // An earlier export, and a folder where the second copy must go.
        fs::create_dir_all(f.out.join(format!("wav/{}.wav", ids[1]))).unwrap();
        fs::write(f.out.join("manifest.jsonl"), b"{}\n").unwrap();

        let forced = ExportOptions {
            all: false,
            force: true,
            observed: false,
        };
        assert!(export(&f.db, &f.recordings, &f.out, forced).is_err());
        assert!(!f.out.join("manifest.jsonl").exists());
        assert!(!f.out.join("manifest.jsonl.partial").exists());
    }

    #[test]
    fn a_folder_with_only_ds_store_is_empty() {
        let f = fixture();
        database_with(&f, &[]);
        fs::create_dir_all(&f.out).unwrap();
        fs::write(f.out.join(".DS_Store"), b"x").unwrap();
        export(&f.db, &f.recordings, &f.out, ExportOptions::default()).unwrap();
        assert!(f.out.join("manifest.jsonl").exists());
    }

    #[test]
    fn observed_edits_are_in_every_line_and_exported_with_the_flag() {
        let f = fixture();
        let (conn, ids) = database_with(
            &f,
            &[
                ("a.wav", "invented one"),
                ("b.wav", "invented two"),
                ("c.wav", "invented three"),
            ],
        );
        // Reviewed and edited; edited only; neither.
        conn.execute(
            "UPDATE transcription_history SET reviewed_at = 5,
             observed_text = 'Invented one!', observed_verdict = 'not_a_fix' WHERE id = ?1",
            [ids[0]],
        )
        .unwrap();
        conn.execute(
            "UPDATE transcription_history SET
             observed_text = 'invented 2', observed_verdict = 'pair' WHERE id = ?1",
            [ids[1]],
        )
        .unwrap();
        drop(conn);

        // By default: the reviewed row only, with its edit.
        let summary = export(&f.db, &f.recordings, &f.out, ExportOptions::default()).unwrap();
        assert_eq!((summary.exported, summary.skipped_not_reviewed), (1, 2));
        assert_eq!(summary.with_observed, 1);
        let lines = manifest(&f.out);
        assert_eq!(lines[0]["id"], ids[0]);
        assert_eq!(lines[0]["observed_text"], "Invented one!");
        assert_eq!(lines[0]["observed_verdict"], "not_a_fix");

        // With --observed: the edited row too, unreviewed.
        let options = ExportOptions {
            observed: true,
            force: true,
            ..ExportOptions::default()
        };
        let summary = export(&f.db, &f.recordings, &f.out, options).unwrap();
        assert_eq!((summary.exported, summary.skipped_not_reviewed), (2, 1));
        assert_eq!(summary.with_observed, 2);
        let lines = manifest(&f.out);
        assert_eq!(lines[1]["id"], ids[1]);
        assert_eq!(lines[1]["reviewed"], false);
        assert_eq!(lines[1]["corrected_text"], Value::Null);
        assert_eq!(lines[1]["observed_text"], "invented 2");
        assert_eq!(lines[1]["observed_verdict"], "pair");

        // With --all, a row with no edit has nulls.
        let options = ExportOptions {
            all: true,
            force: true,
            ..ExportOptions::default()
        };
        export(&f.db, &f.recordings, &f.out, options).unwrap();
        let lines = manifest(&f.out);
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[2]["observed_text"], Value::Null);
        assert_eq!(lines[2]["observed_verdict"], Value::Null);
    }

    #[test]
    fn a_missing_database_is_an_error() {
        let f = fixture();
        assert!(export(&f.db, &f.recordings, &f.out, ExportOptions::default()).is_err());
    }
}
