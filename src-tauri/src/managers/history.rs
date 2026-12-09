use anyhow::{anyhow, Result};
use chrono::{DateTime, Local, Utc};
use log::{debug, error, info, warn};
use rusqlite::{params, Connection, OptionalExtension};
use rusqlite_migration::{MigrationDefinitionError, Migrations, M};
use serde::{Deserialize, Serialize};
use specta::Type;
use std::fs;
use std::path::PathBuf;
use tauri::AppHandle;
use tauri_specta::Event;

use crate::language_detection::{LanguageDecision, LanguageSource};

/// Database migrations for transcription history.
/// Each migration is applied in order. The library tracks which migrations
/// have been applied using SQLite's user_version pragma.
///
/// Note: For users upgrading from tauri-plugin-sql, migrate_from_tauri_plugin_sql()
/// converts the old _sqlx_migrations table tracking to the user_version pragma,
/// ensuring migrations don't re-run on existing databases.
static MIGRATIONS: &[M] = &[
    M::up(
        "CREATE TABLE IF NOT EXISTS transcription_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            saved BOOLEAN NOT NULL DEFAULT 0,
            title TEXT NOT NULL,
            transcription_text TEXT NOT NULL
        );",
    ),
    M::up("ALTER TABLE transcription_history ADD COLUMN post_processed_text TEXT;"),
    M::up("ALTER TABLE transcription_history ADD COLUMN post_process_prompt TEXT;"),
    M::up("ALTER TABLE transcription_history ADD COLUMN post_process_requested BOOLEAN NOT NULL DEFAULT 0;"),
];

/// Nullable columns added outside [`MIGRATIONS`], with their types; see
/// [`HistoryManager::apply_migrations`].
pub(crate) const ADDED_COLUMNS: &[(&str, &str)] = &[
    ("source_name", "TEXT"),
    ("language", "TEXT"),
    ("language_source", "TEXT"),
    ("context_json", "TEXT"),
    ("raw_text", "TEXT"),
    ("final_text", "TEXT"),
    ("corrected_text", "TEXT"),
    ("reviewed_at", "INTEGER"),
    ("observed_text", "TEXT"),
    ("observed_at", "INTEGER"),
    ("observed_verdict", "TEXT"),
];

/// How many of the newest dictations with an edit the correction watch
/// saved (and no review) retention keeps; older ones prune like any other.
const KEPT_EDITS: usize = 1_000;

/// The rows retention may delete: unsaved dictations that are not part of
/// the answer key (never reviewed or corrected) and not among the newest
/// `kept_edits` with a saved edit. Transcribed files are only ever deleted
/// explicitly.
fn prunable(kept_edits: usize) -> String {
    let unreviewed = "saved = 0 AND source_name IS NULL AND reviewed_at IS NULL \
        AND corrected_text IS NULL";
    format!(
        "{unreviewed} AND (observed_text IS NULL OR id NOT IN (\
            SELECT id FROM transcription_history \
            WHERE {unreviewed} AND observed_text IS NOT NULL \
            ORDER BY timestamp DESC, id DESC LIMIT {kept_edits}))"
    )
}

/// Every column a [`HistoryEntry`] is read from.
const ENTRY_COLUMNS: &str = "id, file_name, timestamp, saved, title, transcription_text, \
    post_processed_text, post_process_prompt, post_process_requested, source_name, language, \
    language_source, context_json, raw_text, final_text, corrected_text, reviewed_at, \
    observed_text, observed_at, observed_verdict";

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct PaginatedHistory {
    pub entries: Vec<HistoryEntry>,
    pub has_more: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, Type, tauri_specta::Event)]
#[serde(tag = "action")]
pub enum HistoryUpdatePayload {
    #[serde(rename = "added")]
    Added { entry: HistoryEntry },
    #[serde(rename = "updated")]
    Updated { entry: HistoryEntry },
    #[serde(rename = "deleted")]
    Deleted { id: i64 },
    #[serde(rename = "toggled")]
    Toggled { id: i64 },
}

#[derive(Clone, Debug, Serialize, Deserialize, Type)]
pub struct HistoryEntry {
    pub id: i64,
    pub file_name: String,
    pub timestamp: i64,
    pub saved: bool,
    pub title: String,
    pub transcription_text: String,
    pub post_processed_text: Option<String>,
    pub post_process_prompt: Option<String>,
    pub post_process_requested: bool,
    /// The name of the file this entry was transcribed from; `None` for a
    /// dictation.
    pub source_name: Option<String>,
    /// The language it was transcribed in, when known.
    pub language: Option<String>,
    /// How that language was chosen; `None` before it was recorded.
    pub language_source: Option<LanguageSource>,
    /// Handy++: the screen context and the engine input of a dictation, as
    /// one JSON object; `None` when not kept.
    pub context_json: Option<String>,
    /// Handy++: the model's output before any fixing.
    pub raw_text: Option<String>,
    /// Handy++: what was pasted, after post-processing and the user's hook.
    pub final_text: Option<String>,
    /// Handy++: what should have been pasted, as the user fixed it; `None`
    /// when not corrected.
    pub corrected_text: Option<String>,
    /// Handy++: unix seconds when the user confirmed this entry, by
    /// correcting it or marking it right; `None` when not reviewed.
    pub reviewed_at: Option<i64>,
    /// Handy++: the pasted text as the user edited it in the field it went
    /// into, seen by the correction watch; `None` when no edit was seen.
    /// Not a review: it may be a change of wording.
    pub observed_text: Option<String>,
    /// Handy++: unix seconds when that edit was saved.
    pub observed_at: Option<i64>,
    /// Handy++: what the learner made of that edit: `learned`, `candidate`,
    /// `pair`, `undone`, `rejected`, `unchecked` (the recording check could
    /// not run) or `not_a_fix`; `pending` until it is done, and `rewritten`
    /// when the edit is a rewrite, which the learner does not judge.
    pub observed_verdict: Option<String>,
}

/// A re-transcription's results for [`HistoryManager::update_transcription`].
struct Retranscription {
    transcription_text: String,
    post_processed_text: Option<String>,
    post_process_prompt: Option<String>,
    language: Option<LanguageDecision>,
    raw_text: String,
    context_json: Option<String>,
}

/// Handy++ details of a dictation, stored alongside its text.
#[derive(Clone, Debug, Default)]
pub struct DictationDetails {
    pub raw_text: Option<String>,
    pub context_json: Option<String>,
}

pub struct HistoryManager {
    app_handle: AppHandle,
    recordings_dir: PathBuf,
    db_path: PathBuf,
}

/// A transcription's language as its two columns.
fn split_language(language: Option<LanguageDecision>) -> (Option<String>, Option<LanguageSource>) {
    match language {
        Some(decision) => (decision.language, Some(decision.source)),
        None => (None, None),
    }
}

impl HistoryManager {
    pub fn new(app_handle: &AppHandle) -> Result<Self> {
        // Create recordings directory in app data dir
        let app_data_dir = crate::portable::app_data_dir(app_handle)?;
        let recordings_dir = app_data_dir.join("recordings");
        let db_path = app_data_dir.join("history.db");

        // Ensure recordings directory exists
        if !recordings_dir.exists() {
            fs::create_dir_all(&recordings_dir)?;
            debug!("Created recordings directory: {:?}", recordings_dir);
        }

        let manager = Self {
            app_handle: app_handle.clone(),
            recordings_dir,
            db_path,
        };

        // Initialize database and run migrations synchronously
        manager.init_database()?;

        Ok(manager)
    }

    fn init_database(&self) -> Result<()> {
        info!("Initializing database at {:?}", self.db_path);

        let mut conn = Connection::open(&self.db_path)?;

        // Handle migration from tauri-plugin-sql to rusqlite_migration
        // tauri-plugin-sql used _sqlx_migrations table, rusqlite_migration uses user_version pragma
        self.migrate_from_tauri_plugin_sql(&conn)?;

        // Validate migrations in debug builds
        #[cfg(debug_assertions)]
        Migrations::new(MIGRATIONS.to_vec())
            .validate()
            .expect("Invalid migrations");

        // Get current version before migration
        let version_before: i32 =
            conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
        debug!("Database version before migration: {}", version_before);

        Self::apply_migrations(&mut conn)?;

        // Get version after migration
        let version_after: i32 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;

        if version_after > version_before {
            info!(
                "Database migrated from version {} to {}",
                version_before, version_after
            );
        } else {
            debug!("Database already at latest version {}", version_after);
        }

        Ok(())
    }

    /// Bring the schema up to date. A newer Handy's database opens as is:
    /// migrations only add columns, and every query names its columns.
    pub(crate) fn apply_migrations(conn: &mut Connection) -> Result<()> {
        match Migrations::new(MIGRATIONS.to_vec()).to_latest(conn) {
            Err(rusqlite_migration::Error::MigrationDefinition(
                MigrationDefinitionError::DatabaseTooFarAhead,
            )) => {
                warn!("history.db is from a newer version of Handy; opening it without migrating")
            }
            other => other?,
        }

        // Not a migration: a higher user_version makes released builds refuse
        // the database, while an extra nullable column is invisible to them.
        for (column, kind) in ADDED_COLUMNS {
            if !Self::has_column(conn, column)? {
                conn.execute(
                    &format!("ALTER TABLE transcription_history ADD COLUMN {column} {kind}"),
                    [],
                )?;
                info!("Added the {column} column to transcription history");
            }
        }
        // Handy++: what was learned from the user's corrections.
        crate::learn::store::ensure_table(conn)?;

        Ok(())
    }

    pub(crate) fn has_column(conn: &Connection, name: &str) -> Result<bool> {
        Ok(conn.query_row(
            "SELECT COUNT(*) > 0 FROM pragma_table_info('transcription_history') WHERE name = ?1",
            [name],
            |row| row.get(0),
        )?)
    }

    /// Migrate from tauri-plugin-sql's migration tracking to rusqlite_migration's.
    /// tauri-plugin-sql used a _sqlx_migrations table, while rusqlite_migration uses
    /// SQLite's user_version pragma. This function checks if the old system was in use
    /// and sets the user_version accordingly so migrations don't re-run.
    fn migrate_from_tauri_plugin_sql(&self, conn: &Connection) -> Result<()> {
        // Check if the old _sqlx_migrations table exists
        let has_sqlx_migrations: bool = conn
            .query_row(
                "SELECT COUNT(*) > 0 FROM sqlite_master WHERE type='table' AND name='_sqlx_migrations'",
                [],
                |row| row.get(0),
            )
            .unwrap_or(false);

        if !has_sqlx_migrations {
            return Ok(());
        }

        // Check current user_version
        let current_version: i32 =
            conn.pragma_query_value(None, "user_version", |row| row.get(0))?;

        if current_version > 0 {
            // Already migrated to rusqlite_migration system
            return Ok(());
        }

        // Get the highest version from the old migrations table
        let old_version: i32 = conn
            .query_row(
                "SELECT COALESCE(MAX(version), 0) FROM _sqlx_migrations WHERE success = 1",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);

        if old_version > 0 {
            info!(
                "Migrating from tauri-plugin-sql (version {}) to rusqlite_migration",
                old_version
            );

            // Set user_version to match the old migration state
            conn.pragma_update(None, "user_version", old_version)?;

            // Optionally drop the old migrations table (keeping it doesn't hurt)
            // conn.execute("DROP TABLE IF EXISTS _sqlx_migrations", [])?;

            info!(
                "Migration tracking converted: user_version set to {}",
                old_version
            );
        }

        Ok(())
    }

    fn get_connection(&self) -> Result<Connection> {
        Ok(Connection::open(&self.db_path)?)
    }

    /// Handy++: where the history database is, for the tables kept beside
    /// the history (see `learn::store`).
    pub fn db_path(&self) -> &std::path::Path {
        &self.db_path
    }

    fn map_history_entry(row: &rusqlite::Row<'_>) -> rusqlite::Result<HistoryEntry> {
        Ok(HistoryEntry {
            id: row.get("id")?,
            file_name: row.get("file_name")?,
            timestamp: row.get("timestamp")?,
            saved: row.get("saved")?,
            title: row.get("title")?,
            transcription_text: row.get("transcription_text")?,
            post_processed_text: row.get("post_processed_text")?,
            post_process_prompt: row.get("post_process_prompt")?,
            post_process_requested: row.get("post_process_requested")?,
            source_name: row.get("source_name")?,
            language: row.get("language")?,
            language_source: row
                .get::<_, Option<String>>("language_source")?
                .as_deref()
                .and_then(LanguageSource::parse),
            context_json: row.get("context_json")?,
            raw_text: row.get("raw_text")?,
            final_text: row.get("final_text")?,
            corrected_text: row.get("corrected_text")?,
            reviewed_at: row.get("reviewed_at")?,
            observed_text: row.get("observed_text")?,
            observed_at: row.get("observed_at")?,
            observed_verdict: row.get("observed_verdict")?,
        })
    }

    pub fn recordings_dir(&self) -> &std::path::Path {
        &self.recordings_dir
    }

    /// Save a new history entry to the database.
    /// The WAV file should already have been written to the recordings directory.
    pub fn save_entry(
        &self,
        file_name: String,
        transcription_text: String,
        post_process_requested: bool,
        post_processed_text: Option<String>,
        post_process_prompt: Option<String>,
        language: Option<LanguageDecision>,
        details: DictationDetails,
    ) -> Result<HistoryEntry> {
        let (language, language_source) = split_language(language);
        let entry = self.insert_entry(HistoryEntry {
            id: 0,
            file_name,
            timestamp: Utc::now().timestamp(),
            saved: false,
            title: String::new(),
            transcription_text,
            post_processed_text,
            post_process_prompt,
            post_process_requested,
            source_name: None,
            language,
            language_source,
            context_json: details.context_json,
            raw_text: details.raw_text,
            final_text: None,
            corrected_text: None,
            reviewed_at: None,
            observed_text: None,
            observed_at: None,
            observed_verdict: None,
        })?;

        self.cleanup_old_entries()?;

        Ok(entry)
    }

    /// Save the entry for a file whose audio is already at `file_name`.
    /// Retention never removes it (only deleting it does); never
    /// post-processed.
    pub fn save_file_entry(&self, file_name: String, source_name: String) -> Result<HistoryEntry> {
        self.insert_entry(HistoryEntry {
            id: 0,
            file_name,
            timestamp: Utc::now().timestamp(),
            saved: false,
            title: String::new(),
            transcription_text: String::new(),
            post_processed_text: None,
            post_process_prompt: None,
            post_process_requested: false,
            source_name: Some(source_name),
            language: None,
            language_source: None,
            context_json: None,
            raw_text: None,
            final_text: None,
            corrected_text: None,
            reviewed_at: None,
            observed_text: None,
            observed_at: None,
            observed_verdict: None,
        })
    }

    /// Insert `entry`, filling in its id and title, and announce it.
    fn insert_entry(&self, mut entry: HistoryEntry) -> Result<HistoryEntry> {
        entry.title = self.format_timestamp_title(entry.timestamp);

        let conn = self.get_connection()?;
        entry.id = Self::insert_row(&conn, &entry)?;

        debug!("Saved history entry with id {}", entry.id);

        // Emit typed event for real-time frontend updates
        if let Err(e) = (HistoryUpdatePayload::Added {
            entry: entry.clone(),
        })
        .emit(&self.app_handle)
        {
            error!("Failed to emit history-updated event: {}", e);
        }

        Ok(entry)
    }

    fn insert_row(conn: &Connection, entry: &HistoryEntry) -> Result<i64> {
        conn.execute(
            "INSERT INTO transcription_history (
                file_name,
                timestamp,
                saved,
                title,
                transcription_text,
                post_processed_text,
                post_process_prompt,
                post_process_requested,
                source_name,
                language,
                language_source,
                context_json,
                raw_text,
                final_text
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
            params![
                &entry.file_name,
                entry.timestamp,
                entry.saved,
                &entry.title,
                &entry.transcription_text,
                &entry.post_processed_text,
                &entry.post_process_prompt,
                entry.post_process_requested,
                &entry.source_name,
                &entry.language,
                entry.language_source.map(LanguageSource::as_str),
                &entry.context_json,
                &entry.raw_text,
                &entry.final_text,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// Records what a dictation finally pasted, after post-processing and the
    /// user's hook (history is saved before the hook runs).
    /// Announces the entry so an open History page shows what was pasted.
    pub fn set_final_text(&self, id: i64, final_text: &str) -> Result<()> {
        let conn = self.get_connection()?;
        let entry = Self::set_final_text_with_conn(&conn, id, final_text)?;
        self.emit_updated(&entry);
        Ok(())
    }

    fn set_final_text_with_conn(
        conn: &Connection,
        id: i64,
        final_text: &str,
    ) -> Result<HistoryEntry> {
        let updated = conn.execute(
            "UPDATE transcription_history SET final_text = ?1 WHERE id = ?2",
            params![final_text, id],
        )?;
        if updated == 0 {
            return Err(anyhow!("History entry {} not found", id));
        }
        Self::entry_with_conn(conn, id)
    }

    /// Update an existing history entry with new transcription results (used by retry).
    pub fn update_transcription(
        &self,
        id: i64,
        transcription_text: String,
        post_processed_text: Option<String>,
        post_process_prompt: Option<String>,
        language: Option<LanguageDecision>,
        raw_text: String,
        context_json: Option<String>,
    ) -> Result<HistoryEntry> {
        let conn = self.get_connection()?;
        let entry = Self::update_transcription_with_conn(
            &conn,
            id,
            Retranscription {
                transcription_text,
                post_processed_text,
                post_process_prompt,
                language,
                raw_text,
                context_json,
            },
        )?;

        debug!("Updated transcription for history entry {}", id);

        if let Err(e) = (HistoryUpdatePayload::Updated {
            entry: entry.clone(),
        })
        .emit(&self.app_handle)
        {
            error!("Failed to emit history-updated event: {}", e);
        }

        Ok(entry)
    }

    /// Writes a re-transcription. Nothing was pasted, so `final_text` is
    /// cleared, and with it any edit the correction watch saved of it; `context_json` is replaced only when one is given. A row
    /// marked right as pasted keeps that text as its correction, so the
    /// answer key doesn't change with the new transcription.
    fn update_transcription_with_conn(
        conn: &Connection,
        id: i64,
        update: Retranscription,
    ) -> Result<HistoryEntry> {
        let (language, language_source) = split_language(update.language);
        let updated = conn.execute(
            "UPDATE transcription_history
             SET transcription_text = ?1,
                 post_processed_text = ?2,
                 post_process_prompt = ?3,
                 language = ?4,
                 language_source = ?5,
                 raw_text = ?6,
                 corrected_text = CASE
                     WHEN reviewed_at IS NOT NULL AND corrected_text IS NULL
                     THEN COALESCE(final_text, transcription_text)
                     ELSE corrected_text
                 END,
                 final_text = NULL,
                 observed_text = NULL,
                 observed_at = NULL,
                 observed_verdict = NULL,
                 context_json = COALESCE(?7, context_json)
             WHERE id = ?8",
            params![
                update.transcription_text,
                update.post_processed_text,
                update.post_process_prompt,
                language,
                language_source.map(LanguageSource::as_str),
                update.raw_text,
                update.context_json,
                id
            ],
        )?;

        if updated == 0 {
            return Err(anyhow!("History entry {} not found", id));
        }

        Ok(conn.query_row(
            &format!("SELECT {ENTRY_COLUMNS} FROM transcription_history WHERE id = ?1"),
            params![id],
            Self::map_history_entry,
        )?)
    }

    /// Saves the user's fix of what should have been pasted and marks the
    /// entry reviewed. Trimmed; an empty correction is kept as `""`: nothing
    /// should have come out.
    pub fn set_correction(&self, id: i64, corrected_text: &str) -> Result<HistoryEntry> {
        let conn = self.get_connection()?;
        let entry =
            Self::set_correction_with_conn(&conn, id, corrected_text, Utc::now().timestamp())?;
        self.emit_updated(&entry);
        Ok(entry)
    }

    fn set_correction_with_conn(
        conn: &Connection,
        id: i64,
        corrected_text: &str,
        now: i64,
    ) -> Result<HistoryEntry> {
        let updated = conn.execute(
            "UPDATE transcription_history SET corrected_text = ?1, reviewed_at = ?2 WHERE id = ?3",
            params![corrected_text.trim(), now, id],
        )?;
        if updated == 0 {
            return Err(anyhow!("History entry {} not found", id));
        }
        Self::entry_with_conn(conn, id)
    }

    /// Marks the entry right (`reviewed`) or not reviewed. Either way any
    /// correction it has is kept.
    pub fn set_reviewed(&self, id: i64, reviewed: bool) -> Result<HistoryEntry> {
        let conn = self.get_connection()?;
        let entry = Self::set_reviewed_with_conn(&conn, id, reviewed, Utc::now().timestamp())?;
        self.emit_updated(&entry);
        Ok(entry)
    }

    fn set_reviewed_with_conn(
        conn: &Connection,
        id: i64,
        reviewed: bool,
        now: i64,
    ) -> Result<HistoryEntry> {
        let updated = conn.execute(
            "UPDATE transcription_history SET reviewed_at = ?1 WHERE id = ?2",
            params![reviewed.then_some(now), id],
        )?;
        if updated == 0 {
            return Err(anyhow!("History entry {} not found", id));
        }
        Self::entry_with_conn(conn, id)
    }

    /// Handy++: saves the edit the correction watch saw, with what the
    /// learner made of it so far, replacing any earlier one. Never touches
    /// the correction or the review: those are the user's answer key.
    pub fn set_observed(
        &self,
        id: i64,
        text: &str,
        verdict: crate::learn::observe::ObservedVerdict,
    ) -> Result<()> {
        let conn = self.get_connection()?;
        let entry = Self::set_observed_with_conn(&conn, id, text, verdict, Utc::now().timestamp())?;
        self.emit_updated(&entry);
        Ok(())
    }

    fn set_observed_with_conn(
        conn: &Connection,
        id: i64,
        text: &str,
        verdict: crate::learn::observe::ObservedVerdict,
        now: i64,
    ) -> Result<HistoryEntry> {
        let updated = conn.execute(
            "UPDATE transcription_history
             SET observed_text = ?1, observed_at = ?2, observed_verdict = ?3
             WHERE id = ?4",
            params![text, now, verdict.as_str(), id],
        )?;
        if updated == 0 {
            return Err(anyhow!("History entry {} not found", id));
        }
        Self::entry_with_conn(conn, id)
    }

    /// Handy++: throws away the edit the correction watch saved; the row is
    /// then like any other.
    pub fn discard_observed(&self, id: i64) -> Result<HistoryEntry> {
        let conn = self.get_connection()?;
        let entry = Self::discard_observed_with_conn(&conn, id)?;
        self.emit_updated(&entry);
        Ok(entry)
    }

    fn discard_observed_with_conn(conn: &Connection, id: i64) -> Result<HistoryEntry> {
        let updated = conn.execute(
            "UPDATE transcription_history
             SET observed_text = NULL, observed_at = NULL, observed_verdict = NULL
             WHERE id = ?1",
            params![id],
        )?;
        if updated == 0 {
            return Err(anyhow!("History entry {} not found", id));
        }
        Self::entry_with_conn(conn, id)
    }

    /// Handy++: the learner's final word on a saved edit, once the
    /// recording check is done. Nothing changes on a row without one.
    pub fn set_observed_verdict(
        &self,
        id: i64,
        verdict: crate::learn::observe::ObservedVerdict,
    ) -> Result<()> {
        let conn = self.get_connection()?;
        if let Some(entry) = Self::set_observed_verdict_with_conn(&conn, id, verdict)? {
            self.emit_updated(&entry);
        }
        Ok(())
    }

    fn set_observed_verdict_with_conn(
        conn: &Connection,
        id: i64,
        verdict: crate::learn::observe::ObservedVerdict,
    ) -> Result<Option<HistoryEntry>> {
        let updated = conn.execute(
            "UPDATE transcription_history SET observed_verdict = ?1
             WHERE id = ?2 AND observed_text IS NOT NULL",
            params![verdict.as_str(), id],
        )?;
        if updated == 0 {
            return Ok(None);
        }
        Ok(Some(Self::entry_with_conn(conn, id)?))
    }

    fn entry_with_conn(conn: &Connection, id: i64) -> Result<HistoryEntry> {
        Ok(conn.query_row(
            &format!("SELECT {ENTRY_COLUMNS} FROM transcription_history WHERE id = ?1"),
            params![id],
            Self::map_history_entry,
        )?)
    }

    fn emit_updated(&self, entry: &HistoryEntry) {
        if let Err(e) = (HistoryUpdatePayload::Updated {
            entry: entry.clone(),
        })
        .emit(&self.app_handle)
        {
            error!("Failed to emit history-updated event: {}", e);
        }
    }

    pub fn cleanup_old_entries(&self) -> Result<()> {
        let retention_period = crate::settings::get_recording_retention_period(&self.app_handle);

        match retention_period {
            crate::settings::RecordingRetentionPeriod::Never => {
                // Don't delete anything
                Ok(())
            }
            crate::settings::RecordingRetentionPeriod::PreserveLimit => {
                // Use the old count-based logic with history_limit
                let limit = crate::settings::get_history_limit(&self.app_handle);
                self.cleanup_by_count(limit)
            }
            _ => {
                // Use time-based logic
                self.cleanup_by_time(retention_period)
            }
        }
    }

    fn delete_entries_and_files(&self, entries: &[(i64, String)]) -> Result<usize> {
        if entries.is_empty() {
            return Ok(0);
        }
        let conn = self.get_connection()?;
        Self::delete_entries_and_files_with(&conn, &self.recordings_dir, entries)
    }

    fn delete_entries_and_files_with(
        conn: &Connection,
        recordings_dir: &std::path::Path,
        entries: &[(i64, String)],
    ) -> Result<usize> {
        let mut deleted_count = 0;

        for (id, file_name) in entries {
            // Delete database entry
            conn.execute(
                "DELETE FROM transcription_history WHERE id = ?1",
                params![id],
            )?;

            // Delete WAV file
            let file_path = recordings_dir.join(file_name);
            if file_path.exists() {
                if let Err(e) = crate::saved_audio::remove_recording(&file_path) {
                    error!("Failed to delete WAV file {}: {}", file_name, e);
                } else {
                    debug!("Deleted old WAV file: {}", file_name);
                    deleted_count += 1;
                }
            }
        }
        Self::forget_unlearned_if_empty(conn)?;

        Ok(deleted_count)
    }

    /// Handy++: once the history is empty, the learned-corrections pairs and
    /// candidates it came from go too; learned and rejected words stay.
    fn forget_unlearned_if_empty(conn: &Connection) -> Result<()> {
        let left: i64 = conn.query_row("SELECT COUNT(*) FROM transcription_history", [], |r| {
            r.get(0)
        })?;
        if left == 0 {
            crate::learn::store::forget_unlearned(conn)?;
        }
        Ok(())
    }

    /// The ids and WAVs of rows retention prunes beyond the newest `limit`.
    /// Only rows matching [`prunable`] count toward the limit.
    fn prunable_by_count(
        conn: &Connection,
        limit: usize,
        kept_edits: usize,
    ) -> Result<Vec<(i64, String)>> {
        let mut stmt = conn.prepare(&format!(
            "SELECT id, file_name FROM transcription_history WHERE {} ORDER BY timestamp DESC",
            prunable(kept_edits)
        ))?;
        let entries = stmt
            .query_map([], |row| {
                Ok((row.get::<_, i64>("id")?, row.get::<_, String>("file_name")?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(entries.into_iter().skip(limit).collect())
    }

    /// The ids and WAVs of rows retention prunes that are older than `cutoff`.
    fn prunable_before(
        conn: &Connection,
        cutoff: i64,
        kept_edits: usize,
    ) -> Result<Vec<(i64, String)>> {
        let mut stmt = conn.prepare(&format!(
            "SELECT id, file_name FROM transcription_history WHERE {} AND timestamp < ?1",
            prunable(kept_edits)
        ))?;
        let entries = stmt
            .query_map(params![cutoff], |row| {
                Ok((row.get::<_, i64>("id")?, row.get::<_, String>("file_name")?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(entries)
    }

    fn cleanup_by_count(&self, limit: usize) -> Result<()> {
        let conn = self.get_connection()?;
        let entries_to_delete = Self::prunable_by_count(&conn, limit, KEPT_EDITS)?;
        let deleted_count = self.delete_entries_and_files(&entries_to_delete)?;
        if deleted_count > 0 {
            debug!("Cleaned up {} old history entries by count", deleted_count);
        }
        Ok(())
    }

    fn cleanup_by_time(
        &self,
        retention_period: crate::settings::RecordingRetentionPeriod,
    ) -> Result<()> {
        let conn = self.get_connection()?;

        // Calculate cutoff timestamp (current time minus retention period)
        let now = Utc::now().timestamp();
        let cutoff_timestamp = match retention_period {
            crate::settings::RecordingRetentionPeriod::Days3 => now - (3 * 24 * 60 * 60), // 3 days in seconds
            crate::settings::RecordingRetentionPeriod::Weeks2 => now - (2 * 7 * 24 * 60 * 60), // 2 weeks in seconds
            crate::settings::RecordingRetentionPeriod::Months3 => now - (3 * 30 * 24 * 60 * 60), // 3 months in seconds (approximate)
            _ => unreachable!("Should not reach here"),
        };

        let entries_to_delete = Self::prunable_before(&conn, cutoff_timestamp, KEPT_EDITS)?;
        let deleted_count = self.delete_entries_and_files(&entries_to_delete)?;

        if deleted_count > 0 {
            debug!(
                "Cleaned up {} old history entries based on retention period",
                deleted_count
            );
        }

        Ok(())
    }

    pub async fn get_history_entries(
        &self,
        cursor: Option<i64>,
        limit: Option<usize>,
    ) -> Result<PaginatedHistory> {
        let conn = self.get_connection()?;
        let limit = limit.map(|l| l.min(100));

        let mut entries: Vec<HistoryEntry> = match (cursor, limit) {
            (Some(cursor_id), Some(lim)) => {
                let fetch_count = (lim + 1) as i64;
                let mut stmt = conn.prepare(&format!(
                    "SELECT {ENTRY_COLUMNS}
                     FROM transcription_history
                     WHERE id < ?1
                     ORDER BY id DESC
                     LIMIT ?2"
                ))?;
                let result = stmt
                    .query_map(params![cursor_id, fetch_count], Self::map_history_entry)?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                result
            }
            (None, Some(lim)) => {
                let fetch_count = (lim + 1) as i64;
                let mut stmt = conn.prepare(&format!(
                    "SELECT {ENTRY_COLUMNS}
                     FROM transcription_history
                     ORDER BY id DESC
                     LIMIT ?1"
                ))?;
                let result = stmt
                    .query_map(params![fetch_count], Self::map_history_entry)?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                result
            }
            (_, None) => {
                let mut stmt = conn.prepare(&format!(
                    "SELECT {ENTRY_COLUMNS}
                     FROM transcription_history
                     ORDER BY id DESC"
                ))?;
                let result = stmt
                    .query_map([], Self::map_history_entry)?
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                result
            }
        };

        let has_more = limit.is_some_and(|lim| entries.len() > lim);
        if has_more {
            entries.pop();
        }

        Ok(PaginatedHistory { entries, has_more })
    }

    #[cfg(test)]
    fn get_latest_entry_with_conn(conn: &Connection) -> Result<Option<HistoryEntry>> {
        let mut stmt = conn.prepare(&format!(
            "SELECT {ENTRY_COLUMNS}
             FROM transcription_history
             ORDER BY timestamp DESC
             LIMIT 1"
        ))?;

        let entry = stmt.query_row([], Self::map_history_entry).optional()?;
        Ok(entry)
    }

    /// Get the latest dictation with non-empty transcription text. Files are
    /// left out: a long file's transcript is never the "last transcript".
    pub fn get_latest_completed_entry(&self) -> Result<Option<HistoryEntry>> {
        let conn = self.get_connection()?;
        Self::get_latest_completed_entry_with_conn(&conn)
    }

    fn get_latest_completed_entry_with_conn(conn: &Connection) -> Result<Option<HistoryEntry>> {
        let mut stmt = conn.prepare(&format!(
            "SELECT {ENTRY_COLUMNS}
             FROM transcription_history
             WHERE transcription_text != '' AND source_name IS NULL
             ORDER BY timestamp DESC
             LIMIT 1"
        ))?;

        let entry = stmt.query_row([], Self::map_history_entry).optional()?;
        Ok(entry)
    }

    pub async fn toggle_saved_status(&self, id: i64) -> Result<()> {
        let conn = self.get_connection()?;

        // Get current saved status
        let current_saved: bool = conn.query_row(
            "SELECT saved FROM transcription_history WHERE id = ?1",
            params![id],
            |row| row.get("saved"),
        )?;

        let new_saved = !current_saved;

        conn.execute(
            "UPDATE transcription_history SET saved = ?1 WHERE id = ?2",
            params![new_saved, id],
        )?;

        debug!("Toggled saved status for entry {}: {}", id, new_saved);

        // Emit history updated event
        if let Err(e) = (HistoryUpdatePayload::Toggled { id }).emit(&self.app_handle) {
            error!("Failed to emit history-updated event: {}", e);
        }

        Ok(())
    }

    pub fn get_audio_file_path(&self, file_name: &str) -> PathBuf {
        self.recordings_dir.join(file_name)
    }

    pub async fn get_entry_by_id(&self, id: i64) -> Result<Option<HistoryEntry>> {
        let conn = self.get_connection()?;
        let mut stmt = conn.prepare(&format!(
            "SELECT {ENTRY_COLUMNS}
             FROM transcription_history
             WHERE id = ?1"
        ))?;

        let entry = stmt.query_row([id], Self::map_history_entry).optional()?;

        Ok(entry)
    }

    pub async fn delete_entry(&self, id: i64) -> Result<()> {
        let conn = self.get_connection()?;

        // Get the entry to find the file name
        if let Some(entry) = self.get_entry_by_id(id).await? {
            // Delete the audio file first
            let file_path = self.get_audio_file_path(&entry.file_name);
            if file_path.exists() {
                if let Err(e) = crate::saved_audio::remove_recording(&file_path) {
                    error!("Failed to delete audio file {}: {}", entry.file_name, e);
                    // Continue with database deletion even if file deletion fails
                }
            }
        }

        // Delete from database
        conn.execute(
            "DELETE FROM transcription_history WHERE id = ?1",
            params![id],
        )?;
        Self::forget_unlearned_if_empty(&conn)?;

        debug!("Deleted history entry with id: {}", id);

        // Emit history updated event
        if let Err(e) = (HistoryUpdatePayload::Deleted { id }).emit(&self.app_handle) {
            error!("Failed to emit history-updated event: {}", e);
        }

        Ok(())
    }

    fn format_timestamp_title(&self, timestamp: i64) -> String {
        if let Some(utc_datetime) = DateTime::from_timestamp(timestamp, 0) {
            // Convert UTC to local timezone
            let local_datetime = utc_datetime.with_timezone(&Local);
            local_datetime.format("%B %e, %Y - %l:%M%p").to_string()
        } else {
            format!("Recording {}", timestamp)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::{params, Connection};

    fn setup_conn() -> Connection {
        let conn = Connection::open_in_memory().expect("open in-memory db");
        conn.execute_batch(
            "CREATE TABLE transcription_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                saved BOOLEAN NOT NULL DEFAULT 0,
                title TEXT NOT NULL,
                transcription_text TEXT NOT NULL,
                post_processed_text TEXT,
                post_process_prompt TEXT,
                post_process_requested BOOLEAN NOT NULL DEFAULT 0,
                source_name TEXT,
                language TEXT,
                language_source TEXT,
                context_json TEXT,
                raw_text TEXT,
                final_text TEXT,
                corrected_text TEXT,
                reviewed_at INTEGER,
                observed_text TEXT,
                observed_at INTEGER,
                observed_verdict TEXT
            );",
        )
        .expect("create transcription_history table");
        conn
    }

    fn insert_entry(conn: &Connection, timestamp: i64, text: &str, post_processed: Option<&str>) {
        conn.execute(
            "INSERT INTO transcription_history (
                file_name,
                timestamp,
                saved,
                title,
                transcription_text,
                post_processed_text,
                post_process_prompt,
                post_process_requested
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                format!("handy-{}.wav", timestamp),
                timestamp,
                false,
                format!("Recording {}", timestamp),
                text,
                post_processed,
                Option::<String>::None,
                false,
            ],
        )
        .expect("insert history entry");
    }

    fn user_version(conn: &Connection) -> i32 {
        conn.pragma_query_value(None, "user_version", |row| row.get(0))
            .expect("read user_version")
    }

    #[test]
    fn migrating_adds_columns_without_raising_the_version() {
        let mut conn = Connection::open_in_memory().expect("open in-memory db");
        HistoryManager::apply_migrations(&mut conn).expect("migrate");
        for (column, _) in ADDED_COLUMNS {
            assert!(HistoryManager::has_column(&conn, column).expect("read table info"));
        }
        assert_eq!(user_version(&conn), MIGRATIONS.len() as i32);

        // Opening it again changes nothing.
        HistoryManager::apply_migrations(&mut conn).expect("migrate again");
        assert_eq!(user_version(&conn), MIGRATIONS.len() as i32);
    }

    #[test]
    fn migrating_adds_the_learned_corrections_table_and_deleting_keeps_it() {
        let mut conn = Connection::open_in_memory().expect("open in-memory db");
        HistoryManager::apply_migrations(&mut conn).expect("migrate");
        insert_entry(&conn, 100, "Ask Jeff", None);
        let id: i64 = conn
            .query_row("SELECT id FROM transcription_history", [], |r| r.get(0))
            .unwrap();
        crate::learn::store::record(
            &conn,
            Some(id),
            "Jeff",
            "Jev",
            crate::learn::judge::Verdict::Learn,
            None,
            100,
        )
        .unwrap();
        conn.execute("DELETE FROM transcription_history WHERE id = ?1", [id])
            .unwrap();
        let learned = crate::learn::store::learned_words(&conn).unwrap();
        assert_eq!(learned.len(), 1);
        assert_eq!(user_version(&conn), MIGRATIONS.len() as i32);
    }

    #[test]
    fn clearing_the_history_forgets_pairs_and_candidates_only() {
        use crate::learn::judge::Verdict;
        let mut conn = Connection::open_in_memory().expect("open in-memory db");
        HistoryManager::apply_migrations(&mut conn).expect("migrate");
        insert_entry(&conn, 100, "Ask Jeff", None);
        insert_entry(&conn, 101, "Ask Kuper", None);
        let ids: Vec<(i64, String)> = conn
            .prepare("SELECT id, file_name FROM transcription_history")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        let store = |h: &str, c: &str, v| {
            crate::learn::store::record(&conn, Some(ids[0].0), h, c, v, None, 100).unwrap();
        };
        store("Jeff", "Jev", Verdict::Learn);
        store("Cooper", "Kuper", Verdict::Candidate);
        store("big", "large", Verdict::PairOnly);
        store("Jab", "Xi", Verdict::Learn);
        crate::learn::store::reject(&conn, "Xi", 200).unwrap();
        let rows = |conn: &Connection| -> i64 {
            conn.query_row("SELECT COUNT(*) FROM learned_corrections", [], |r| r.get(0))
                .unwrap()
        };
        let dir = std::env::temp_dir();
        HistoryManager::delete_entries_and_files_with(&conn, &dir, &ids[..1]).unwrap();
        assert_eq!(rows(&conn), 4, "one entry left: nothing forgotten");
        HistoryManager::delete_entries_and_files_with(&conn, &dir, &ids[1..]).unwrap();
        assert_eq!(rows(&conn), 2, "learned and rejected stay");
        assert!(crate::learn::store::is_rejected(&conn, "xi").unwrap());
    }

    #[test]
    fn a_database_from_a_newer_handy_still_opens() {
        let mut conn = Connection::open_in_memory().expect("open in-memory db");
        HistoryManager::apply_migrations(&mut conn).expect("migrate");
        conn.execute(
            "ALTER TABLE transcription_history ADD COLUMN from_the_future TEXT",
            [],
        )
        .expect("add newer column");
        conn.pragma_update(None, "user_version", MIGRATIONS.len() as i32 + 3)
            .expect("set newer version");

        HistoryManager::apply_migrations(&mut conn).expect("open newer database");
        insert_entry(&conn, 100, "still works", None);
        let entry = HistoryManager::get_latest_entry_with_conn(&conn)
            .expect("fetch latest entry")
            .expect("entry exists");
        assert_eq!(entry.transcription_text, "still works");
    }

    #[test]
    fn reads_the_language_and_ignores_an_unknown_source() {
        let conn = setup_conn();
        let latest = |source: &str| {
            conn.execute(
                "INSERT INTO transcription_history (file_name, timestamp, title, transcription_text, language, language_source)
                 VALUES ('a.wav', (SELECT COUNT(*) FROM transcription_history), 'a', 'hallo', 'de', ?1)",
                [source],
            )
            .expect("insert entry");
            HistoryManager::get_latest_entry_with_conn(&conn)
                .unwrap()
                .unwrap()
        };
        let entry = latest("detected");
        assert_eq!(entry.language.as_deref(), Some("de"));
        assert_eq!(entry.language_source, Some(LanguageSource::Detected));
        assert_eq!(latest("from_the_future").language_source, None);
    }

    #[test]
    fn migrating_an_existing_database_adds_the_context_columns() {
        // A database as an earlier Handy left it, with one entry in it.
        let mut conn = Connection::open_in_memory().expect("open in-memory db");
        Migrations::new(MIGRATIONS.to_vec())
            .to_latest(&mut conn)
            .expect("migrate");
        for column in ["source_name", "language", "language_source"] {
            conn.execute(
                &format!("ALTER TABLE transcription_history ADD COLUMN {column} TEXT"),
                [],
            )
            .expect("add earlier column");
        }
        insert_entry_without_context(&conn);

        HistoryManager::apply_migrations(&mut conn).expect("migrate to context columns");
        for column in ["context_json", "raw_text", "final_text"] {
            assert!(HistoryManager::has_column(&conn, column).expect("read table info"));
        }
        let old = HistoryManager::get_latest_entry_with_conn(&conn)
            .expect("fetch latest entry")
            .expect("entry exists");
        assert_eq!(old.transcription_text, "before");
        assert_eq!(old.context_json, None);
        assert_eq!(old.raw_text, None);
        assert_eq!(old.final_text, None);
        assert_eq!(user_version(&conn), MIGRATIONS.len() as i32);
    }

    fn insert_entry_without_context(conn: &Connection) {
        conn.execute(
            "INSERT INTO transcription_history (file_name, timestamp, title, transcription_text)
             VALUES ('old.wav', 50, 'old', 'before')",
            [],
        )
        .expect("insert old entry");
    }

    #[test]
    fn context_columns_round_trip() {
        let mut conn = Connection::open_in_memory().expect("open in-memory db");
        HistoryManager::apply_migrations(&mut conn).expect("migrate");
        let entry = HistoryEntry {
            id: 0,
            file_name: "handy-1.wav".into(),
            timestamp: 300,
            saved: false,
            title: "t".into(),
            transcription_text: "Ask Jev.".into(),
            post_processed_text: None,
            post_process_prompt: None,
            post_process_requested: false,
            source_name: None,
            language: None,
            language_source: None,
            context_json: Some(r#"{"context":{},"asr":{"vocabulary":["Jev"]}}"#.into()),
            raw_text: Some("ask jeff".into()),
            final_text: None,
            corrected_text: None,
            reviewed_at: None,
            observed_text: None,
            observed_at: None,
            observed_verdict: None,
        };
        let id = HistoryManager::insert_row(&conn, &entry).expect("insert");
        HistoryManager::set_final_text_with_conn(&conn, id, "Ask Jev!").expect("final text");
        let read = HistoryManager::get_latest_entry_with_conn(&conn)
            .expect("fetch latest entry")
            .expect("entry exists");
        assert_eq!(read.context_json, entry.context_json);
        assert_eq!(read.raw_text.as_deref(), Some("ask jeff"));
        assert_eq!(read.final_text.as_deref(), Some("Ask Jev!"));
        assert!(HistoryManager::set_final_text_with_conn(&conn, id + 1, "x").is_err());

        // A retry replaces the raw text, clears what was pasted, and keeps
        // the stored context unless given a new one.
        let retried = HistoryManager::update_transcription_with_conn(
            &conn,
            id,
            Retranscription {
                transcription_text: "Ask Jev again.".into(),
                post_processed_text: None,
                post_process_prompt: None,
                language: None,
                raw_text: "ask jev again".into(),
                context_json: None,
            },
        )
        .expect("retry");
        assert_eq!(retried.raw_text.as_deref(), Some("ask jev again"));
        assert_eq!(retried.final_text, None);
        assert_eq!(retried.context_json, entry.context_json);
        let replaced = HistoryManager::update_transcription_with_conn(
            &conn,
            id,
            Retranscription {
                transcription_text: "x".into(),
                post_processed_text: None,
                post_process_prompt: None,
                language: None,
                raw_text: "x".into(),
                context_json: Some("{}".into()),
            },
        )
        .expect("retry with context");
        assert_eq!(replaced.context_json.as_deref(), Some("{}"));
    }

    #[test]
    fn migrating_a_database_without_review_columns_keeps_its_rows() {
        // A database as the Handy++ before corrections left it, with an entry.
        let mut conn = Connection::open_in_memory().expect("open in-memory db");
        Migrations::new(MIGRATIONS.to_vec())
            .to_latest(&mut conn)
            .expect("migrate");
        for (column, _) in &ADDED_COLUMNS[..6] {
            conn.execute(
                &format!("ALTER TABLE transcription_history ADD COLUMN {column} TEXT"),
                [],
            )
            .expect("add earlier column");
        }
        conn.execute(
            "INSERT INTO transcription_history (file_name, timestamp, title, transcription_text, raw_text, final_text, context_json)
             VALUES ('old.wav', 50, 'old', 'ask jeff', 'ask jeff', 'Ask Jeff.', '{}')",
            [],
        )
        .expect("insert old entry");

        HistoryManager::apply_migrations(&mut conn).expect("migrate to review columns");
        // Running it again is harmless.
        HistoryManager::apply_migrations(&mut conn).expect("migrate again");
        let kind: String = conn
            .query_row(
                "SELECT type FROM pragma_table_info('transcription_history') WHERE name = 'reviewed_at'",
                [],
                |row| row.get(0),
            )
            .expect("read column type");
        assert_eq!(kind, "INTEGER");
        let old = HistoryManager::get_latest_entry_with_conn(&conn)
            .expect("fetch latest entry")
            .expect("entry exists");
        assert_eq!(old.transcription_text, "ask jeff");
        assert_eq!(old.final_text.as_deref(), Some("Ask Jeff."));
        assert_eq!(old.context_json.as_deref(), Some("{}"));
        assert_eq!(old.corrected_text, None);
        assert_eq!(old.reviewed_at, None);
        assert_eq!(user_version(&conn), MIGRATIONS.len() as i32);
    }

    #[test]
    fn correcting_marking_and_unmarking_an_entry() {
        let conn = setup_conn();
        insert_entry(&conn, 100, "ask jeff", None);
        let id = HistoryManager::get_latest_entry_with_conn(&conn)
            .unwrap()
            .unwrap()
            .id;

        // Marking right without editing: reviewed, no correction.
        let marked = HistoryManager::set_reviewed_with_conn(&conn, id, true, 1_000).unwrap();
        assert_eq!(marked.reviewed_at, Some(1_000));
        assert_eq!(marked.corrected_text, None);

        // Unmarking clears only the review.
        let unmarked = HistoryManager::set_reviewed_with_conn(&conn, id, false, 1_001).unwrap();
        assert_eq!(unmarked.reviewed_at, None);
        assert_eq!(unmarked.corrected_text, None);

        // Saving an edit sets both.
        let corrected =
            HistoryManager::set_correction_with_conn(&conn, id, "Ask Jev.", 1_002).unwrap();
        assert_eq!(corrected.corrected_text.as_deref(), Some("Ask Jev."));
        assert_eq!(corrected.reviewed_at, Some(1_002));
        assert_eq!(corrected.transcription_text, "ask jeff");

        // Unmarking a corrected entry keeps the correction.
        let unmarked = HistoryManager::set_reviewed_with_conn(&conn, id, false, 1_003).unwrap();
        assert_eq!(unmarked.reviewed_at, None);
        assert_eq!(unmarked.corrected_text.as_deref(), Some("Ask Jev."));

        assert!(HistoryManager::set_reviewed_with_conn(&conn, id + 1, true, 1).is_err());
        assert!(HistoryManager::set_correction_with_conn(&conn, id + 1, "x", 1).is_err());
    }

    #[test]
    fn an_empty_correction_is_kept_as_an_empty_string() {
        let conn = setup_conn();
        insert_entry(&conn, 100, "um", None);
        let id = HistoryManager::get_latest_entry_with_conn(&conn)
            .unwrap()
            .unwrap()
            .id;
        let corrected = HistoryManager::set_correction_with_conn(&conn, id, "  \n ", 7).unwrap();
        assert_eq!(corrected.corrected_text.as_deref(), Some(""));
        assert_eq!(corrected.reviewed_at, Some(7));
        let trimmed =
            HistoryManager::set_correction_with_conn(&conn, id, " Ask Jev. \n", 8).unwrap();
        assert_eq!(trimmed.corrected_text.as_deref(), Some("Ask Jev."));
    }

    #[test]
    fn setting_the_final_text_returns_the_updated_entry() {
        // The event itself needs an app handle; this is the entry it sends.
        let conn = setup_conn();
        insert_entry(&conn, 100, "ask jev", None);
        let id = HistoryManager::get_latest_entry_with_conn(&conn)
            .unwrap()
            .unwrap()
            .id;
        let entry = HistoryManager::set_final_text_with_conn(&conn, id, "Ask Jev.").unwrap();
        assert_eq!(entry.id, id);
        assert_eq!(entry.final_text.as_deref(), Some("Ask Jev."));
    }

    #[test]
    fn retention_keeps_the_answer_key_and_its_recordings() {
        let dir = tempfile::tempdir().unwrap();
        let recordings = dir.path();
        let conn = setup_conn();
        let mut ids = Vec::new();
        for (name, timestamp) in [
            ("plain", 100),
            ("reviewed", 101),
            ("corrected", 102),
            ("edited", 103),
        ] {
            conn.execute(
                "INSERT INTO transcription_history (file_name, timestamp, title, transcription_text)
                 VALUES (?1, ?2, 't', 'x')",
                params![format!("{name}.wav"), timestamp],
            )
            .unwrap();
            fs::write(recordings.join(format!("{name}.wav")), b"RIFF").unwrap();
            fs::write(recordings.join(format!("{name}.json")), b"{}").unwrap();
            ids.push(conn.last_insert_rowid());
        }
        HistoryManager::set_reviewed_with_conn(&conn, ids[1], true, 5).unwrap();
        HistoryManager::set_correction_with_conn(&conn, ids[2], "y", 5).unwrap();
        // Corrected, then unmarked: still the answer key.
        HistoryManager::set_reviewed_with_conn(&conn, ids[2], false, 6).unwrap();
        // An edit the correction watch saved, never reviewed.
        HistoryManager::set_observed_with_conn(
            &conn,
            ids[3],
            "y",
            crate::learn::observe::ObservedVerdict::NotAFix,
            7,
        )
        .unwrap();
        // A newer plain row that the limit keeps.
        insert_entry(&conn, 200, "newest", None);

        // Past the limit: only the plain row is pruned, and the answer key
        // doesn't count toward the limit.
        let by_count = HistoryManager::prunable_by_count(&conn, 1, KEPT_EDITS).unwrap();
        assert_eq!(by_count, vec![(ids[0], "plain.wav".to_string())]);
        // Past the cutoff: the same.
        let by_time = HistoryManager::prunable_before(&conn, 150, KEPT_EDITS).unwrap();
        assert_eq!(by_time, by_count);

        HistoryManager::delete_entries_and_files_with(&conn, recordings, &by_count).unwrap();
        let left: Vec<i64> = conn
            .prepare("SELECT id FROM transcription_history ORDER BY id")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<std::result::Result<_, _>>()
            .unwrap();
        assert_eq!(left.len(), 4);
        assert!(!left.contains(&ids[0]));
        assert!(!recordings.join("plain.wav").exists());
        assert!(!recordings.join("plain.json").exists());
        for name in ["reviewed", "corrected", "edited"] {
            assert!(recordings.join(format!("{name}.wav")).exists());
            assert!(recordings.join(format!("{name}.json")).exists());
        }
    }

    #[test]
    fn a_saved_edit_is_not_a_review_and_its_verdict_follows() {
        use crate::learn::observe::ObservedVerdict;
        let conn = setup_conn();
        insert_entry(&conn, 100, "invented words here", None);
        let id = HistoryManager::get_latest_entry_with_conn(&conn)
            .unwrap()
            .unwrap()
            .id;
        // A verdict with no edit saved changes nothing.
        assert!(HistoryManager::set_observed_verdict_with_conn(
            &conn,
            id,
            ObservedVerdict::Learned
        )
        .unwrap()
        .is_none());

        let saved = HistoryManager::set_observed_with_conn(
            &conn,
            id,
            "invented word here",
            ObservedVerdict::Unchecked,
            50,
        )
        .unwrap();
        assert_eq!(saved.observed_text.as_deref(), Some("invented word here"));
        assert_eq!(saved.observed_at, Some(50));
        assert_eq!(saved.observed_verdict.as_deref(), Some("unchecked"));
        assert_eq!(saved.corrected_text, None);
        assert_eq!(saved.reviewed_at, None);

        let judged =
            HistoryManager::set_observed_verdict_with_conn(&conn, id, ObservedVerdict::Pair)
                .unwrap()
                .unwrap();
        assert_eq!(judged.observed_verdict.as_deref(), Some("pair"));
        assert_eq!(judged.observed_text.as_deref(), Some("invented word here"));

        // A hand correction leaves the saved edit alone, and the other way.
        HistoryManager::set_correction_with_conn(&conn, id, "Invented words.", 60).unwrap();
        let both = HistoryManager::set_observed_with_conn(
            &conn,
            id,
            "other words",
            ObservedVerdict::NotAFix,
            70,
        )
        .unwrap();
        assert_eq!(both.corrected_text.as_deref(), Some("Invented words."));
        assert_eq!(both.reviewed_at, Some(60));
        assert_eq!(both.observed_text.as_deref(), Some("other words"));
        assert!(HistoryManager::set_observed_with_conn(
            &conn,
            id + 1,
            "x",
            ObservedVerdict::NotAFix,
            1
        )
        .is_err());
    }

    #[test]
    fn retrying_or_discarding_clears_the_saved_edit() {
        use crate::learn::observe::ObservedVerdict;
        let conn = setup_conn();
        insert_entry(&conn, 100, "invented words", None);
        let id = HistoryManager::get_latest_entry_with_conn(&conn)
            .unwrap()
            .unwrap()
            .id;
        let save = || {
            HistoryManager::set_observed_with_conn(
                &conn,
                id,
                "invented word",
                ObservedVerdict::Pending,
                5,
            )
            .unwrap()
        };
        save();
        let retried = HistoryManager::update_transcription_with_conn(
            &conn,
            id,
            Retranscription {
                transcription_text: "other invented words".into(),
                post_processed_text: None,
                post_process_prompt: None,
                language: None,
                raw_text: "other invented words".into(),
                context_json: None,
            },
        )
        .unwrap();
        assert_eq!(
            (
                retried.observed_text,
                retried.observed_at,
                retried.observed_verdict
            ),
            (None, None, None)
        );
        save();
        let discarded = HistoryManager::discard_observed_with_conn(&conn, id).unwrap();
        assert_eq!(
            (
                discarded.observed_text,
                discarded.observed_at,
                discarded.observed_verdict
            ),
            (None, None, None)
        );
        assert_eq!(discarded.transcription_text, "other invented words");
        assert!(HistoryManager::discard_observed_with_conn(&conn, id + 1).is_err());
    }

    #[test]
    fn only_the_newest_saved_edits_are_kept_from_pruning() {
        use crate::learn::observe::ObservedVerdict;
        let conn = setup_conn();
        for timestamp in [100, 101, 102] {
            insert_entry(&conn, timestamp, "invented", None);
            let id = conn.last_insert_rowid();
            HistoryManager::set_observed_with_conn(
                &conn,
                id,
                "invented!",
                ObservedVerdict::NotAFix,
                timestamp,
            )
            .unwrap();
        }
        // A reviewed row with a saved edit doesn't take a place.
        insert_entry(&conn, 103, "invented", None);
        let reviewed = conn.last_insert_rowid();
        HistoryManager::set_observed_with_conn(
            &conn,
            reviewed,
            "invented?",
            ObservedVerdict::NotAFix,
            103,
        )
        .unwrap();
        HistoryManager::set_reviewed_with_conn(&conn, reviewed, true, 104).unwrap();
        let ids =
            |rows: Vec<(i64, String)>| -> Vec<i64> { rows.into_iter().map(|r| r.0).collect() };
        // The newest two kept: the oldest prunes like any row.
        assert_eq!(
            ids(HistoryManager::prunable_before(&conn, 1_000, 2).unwrap()),
            [1]
        );
        assert_eq!(
            ids(HistoryManager::prunable_by_count(&conn, 0, 2).unwrap()),
            [1]
        );
        assert_eq!(
            ids(HistoryManager::prunable_before(&conn, 1_000, 3).unwrap()),
            Vec::<i64>::new()
        );
    }

    #[test]
    fn an_existing_database_gets_the_observed_columns_once() {
        let mut conn = Connection::open_in_memory().expect("open in-memory db");
        Migrations::new(MIGRATIONS.to_vec())
            .to_latest(&mut conn)
            .expect("migrate");
        // As the Handy++ with corrections left it: every column before these.
        let before = ADDED_COLUMNS.len() - 3;
        for (column, kind) in &ADDED_COLUMNS[..before] {
            conn.execute(
                &format!("ALTER TABLE transcription_history ADD COLUMN {column} {kind}"),
                [],
            )
            .expect("add earlier column");
        }
        insert_entry(&conn, 100, "invented old row", None);
        HistoryManager::apply_migrations(&mut conn).expect("migrate");
        HistoryManager::apply_migrations(&mut conn).expect("migrate again");
        for column in ["observed_text", "observed_at", "observed_verdict"] {
            let count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM pragma_table_info('transcription_history') WHERE name = ?1",
                    [column],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(count, 1, "{column}");
        }
        let old = HistoryManager::get_latest_entry_with_conn(&conn)
            .unwrap()
            .unwrap();
        assert_eq!(old.transcription_text, "invented old row");
        assert_eq!(old.observed_text, None);
        assert_eq!(old.observed_verdict, None);
        assert_eq!(user_version(&conn), MIGRATIONS.len() as i32);
    }

    #[test]
    fn retranscribing_keeps_the_answer_key() {
        let conn = setup_conn();
        insert_entry(&conn, 100, "ask jev", None);
        let id = HistoryManager::get_latest_entry_with_conn(&conn)
            .unwrap()
            .unwrap()
            .id;
        HistoryManager::set_final_text_with_conn(&conn, id, "Ask Jev.").unwrap();
        HistoryManager::set_reviewed_with_conn(&conn, id, true, 1_000).unwrap();
        let retry = || Retranscription {
            transcription_text: "ask jeff".into(),
            post_processed_text: None,
            post_process_prompt: None,
            language: None,
            raw_text: "ask jeff".into(),
            context_json: None,
        };

        // Marked right as pasted: the pasted text becomes its correction.
        let retried = HistoryManager::update_transcription_with_conn(&conn, id, retry()).unwrap();
        assert_eq!(retried.corrected_text.as_deref(), Some("Ask Jev."));
        assert_eq!(retried.reviewed_at, Some(1_000));

        // An existing correction is left alone, and an unreviewed row gets none.
        HistoryManager::set_correction_with_conn(&conn, id, "Ask Jev!", 1_001).unwrap();
        let retried = HistoryManager::update_transcription_with_conn(&conn, id, retry()).unwrap();
        assert_eq!(retried.corrected_text.as_deref(), Some("Ask Jev!"));
        insert_entry(&conn, 200, "other", None);
        let other = HistoryManager::get_latest_entry_with_conn(&conn)
            .unwrap()
            .unwrap();
        let retried =
            HistoryManager::update_transcription_with_conn(&conn, other.id, retry()).unwrap();
        assert_eq!(retried.corrected_text, None);
    }

    #[test]
    fn get_latest_entry_returns_none_when_empty() {
        let conn = setup_conn();
        let entry = HistoryManager::get_latest_entry_with_conn(&conn).expect("fetch latest entry");
        assert!(entry.is_none());
    }

    #[test]
    fn get_latest_entry_returns_newest_entry() {
        let conn = setup_conn();
        insert_entry(&conn, 100, "first", None);
        insert_entry(&conn, 200, "second", Some("processed"));

        let entry = HistoryManager::get_latest_entry_with_conn(&conn)
            .expect("fetch latest entry")
            .expect("entry exists");

        assert_eq!(entry.timestamp, 200);
        assert_eq!(entry.transcription_text, "second");
        assert_eq!(entry.post_processed_text.as_deref(), Some("processed"));
    }

    #[test]
    fn get_latest_completed_entry_skips_empty_entries() {
        let conn = setup_conn();
        insert_entry(&conn, 100, "completed", None);
        insert_entry(&conn, 200, "", None);

        let entry = HistoryManager::get_latest_completed_entry_with_conn(&conn)
            .expect("fetch latest completed entry")
            .expect("completed entry exists");

        assert_eq!(entry.timestamp, 100);
        assert_eq!(entry.transcription_text, "completed");
    }

    #[test]
    fn get_latest_completed_entry_skips_files() {
        let conn = setup_conn();
        insert_entry(&conn, 100, "dictated", None);
        conn.execute(
            "INSERT INTO transcription_history (file_name, timestamp, saved, title, transcription_text, source_name)
             VALUES ('handy-file-1.wav', 200, 1, 'file', 'from a file', 'talk.mp3')",
            [],
        )
        .expect("insert file entry");

        let entry = HistoryManager::get_latest_completed_entry_with_conn(&conn)
            .expect("fetch latest completed entry")
            .expect("completed entry exists");

        assert_eq!(entry.transcription_text, "dictated");
    }
}
