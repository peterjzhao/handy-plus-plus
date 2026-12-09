//! The `learned_corrections` table in the history database: every pair a
//! watch kept, with where it stands. The learned list is the rows with
//! status `learned`. No foreign key: deleting a history entry keeps what was
//! learned from it.

use anyhow::Result;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use specta::Type;

use super::judge::{next_status, Status, Verdict};
use super::replace::{Match, Rule};

/// Creates the table if missing. Not a numbered migration, like the added
/// history columns: a higher `user_version` would make released builds
/// refuse the database, while an extra table is invisible to them.
pub fn ensure_table(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS learned_corrections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            history_id INTEGER,
            heard TEXT NOT NULL,
            corrected TEXT NOT NULL,
            status TEXT NOT NULL,
            seen_count INTEGER NOT NULL DEFAULT 1,
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS learned_corrections_pair
            ON learned_corrections (heard COLLATE NOCASE, corrected COLLATE NOCASE);",
    )?;
    // Added after the table first shipped: whether the pair is written in
    // for the user ('on'), was taken back ('undone'), or neither ('').
    let has_replace = conn
        .prepare("SELECT 1 FROM pragma_table_info('learned_corrections') WHERE name = 'replace'")?
        .exists([])?;
    if !has_replace {
        conn.execute(
            "ALTER TABLE learned_corrections ADD COLUMN replace TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }
    Ok(())
}

/// A learned word as Settings shows it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct LearnedWord {
    /// The word as the user typed it.
    pub word: String,
    /// What it was heard as.
    pub heard: String,
    /// Unix seconds when it was learned or last confirmed.
    pub learned_at: i64,
}

/// Words compared the way the learned list compares them: Unicode
/// lowercase.
pub fn same_word(a: &str, b: &str) -> bool {
    a.to_lowercase() == b.to_lowercase()
}

struct Row {
    id: i64,
    history_id: Option<i64>,
    heard: String,
    corrected: String,
    status: Option<Status>,
    replace: String,
}

/// Every stored row, most recent first. The table stays small (one row per
/// pair), and comparing here gets Unicode case right where SQLite's NOCASE
/// knows only ASCII.
fn rows(conn: &Connection) -> Result<Vec<Row>> {
    let mut stmt = conn.prepare(
        "SELECT id, heard, corrected, status, replace, history_id
         FROM learned_corrections
         ORDER BY updated_at DESC, id DESC",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(Row {
            id: row.get(0)?,
            heard: row.get(1)?,
            corrected: row.get(2)?,
            status: Status::parse(&row.get::<_, String>(3)?),
            replace: row.get(4)?,
            history_id: row.get(5)?,
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// Whether `word` was un-learned or removed: then no pair learns it again
/// on its own.
#[cfg(test)]
pub fn is_rejected(conn: &Connection, word: &str) -> Result<bool> {
    Ok(rows(conn)?
        .iter()
        .any(|r| r.status == Some(Status::Rejected) && same_word(&r.corrected, word)))
}

/// Records one more sighting of `heard` corrected to `corrected` (the same
/// pair ignoring case), and returns where the pair now stands; `None` when
/// nothing is stored (an everyday word the recording did not confirm).
///
/// A sighting from the history entry the pair was last seen in is no new
/// sighting: one dictation never counts as fixing it twice. The second
/// sighting of a learned pair that is `replaceable` turns its replacement
/// on, unless it was taken back before, or another replacement has the same
/// old side: then neither is made, for good.
pub fn record(
    conn: &Connection,
    history_id: Option<i64>,
    heard: &str,
    corrected: &str,
    verdict: Verdict,
    replaceable: Option<Match>,
    now: i64,
) -> Result<Option<Status>> {
    let all = rows(conn)?;
    let stored = all
        .iter()
        .find(|r| same_word(&r.heard, heard) && same_word(&r.corrected, corrected));
    if let Some(row) = stored {
        if history_id.is_some() && row.history_id == history_id {
            return Ok(row.status);
        }
    }
    let word_rejected = all
        .iter()
        .any(|r| r.status == Some(Status::Rejected) && same_word(&r.corrected, corrected));
    let before = if word_rejected {
        Some(Status::Rejected)
    } else {
        stored.and_then(|r| r.status)
    };
    if verdict == Verdict::Drop && stored.is_none() {
        return Ok(None);
    }
    let Some(status) = next_status(before, verdict) else {
        return Ok(None);
    };
    match stored {
        Some(row) => {
            let turn_on = status == Status::Learned && row.replace.is_empty();
            let replace = match replaceable.filter(|_| turn_on) {
                None => row.replace.clone(),
                Some(matching) => {
                    // Another replacement for the same old side: ambiguous.
                    let rivals: Vec<i64> = all
                        .iter()
                        .filter(|r| {
                            r.id != row.id
                                && same_word(&r.heard, heard)
                                && [REPLACE_ON, REPLACE_CAPITALISED, REPLACE_AMBIGUOUS]
                                    .contains(&r.replace.as_str())
                        })
                        .map(|r| r.id)
                        .collect();
                    if rivals.is_empty() {
                        match matching {
                            Match::AnyCase => REPLACE_ON.to_string(),
                            Match::Capitalised => REPLACE_CAPITALISED.to_string(),
                        }
                    } else {
                        for id in rivals {
                            conn.execute(
                                "UPDATE learned_corrections SET replace = ?1 WHERE id = ?2",
                                params![REPLACE_AMBIGUOUS, id],
                            )?;
                        }
                        REPLACE_AMBIGUOUS.to_string()
                    }
                }
            };
            // The latest spelling the user typed is the one learned.
            conn.execute(
                "UPDATE learned_corrections
                 SET status = ?1, seen_count = seen_count + 1, updated_at = ?2,
                     history_id = COALESCE(?3, history_id), corrected = ?4, replace = ?5
                 WHERE id = ?6",
                params![status.as_str(), now, history_id, corrected, replace, row.id],
            )?;
        }
        None => {
            conn.execute(
                "INSERT INTO learned_corrections
                 (history_id, heard, corrected, status, seen_count, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, 1, ?5, ?5)",
                params![history_id, heard, corrected, status.as_str(), now],
            )?;
        }
    }
    Ok(Some(status))
}

/// Rejects `word` (ignoring case) for good: a later correction took it
/// back, or the user removed it in Settings. Every learned or candidate row
/// for it is rejected, and no pair learns it again on its own, so a pair
/// like "Xi" and "she" cannot flip back and forth. Returns how many rows
/// changed. Its replacements end with it.
pub fn reject(conn: &Connection, word: &str, now: i64) -> Result<usize> {
    let mut changed = 0;
    for row in rows(conn)? {
        if same_word(&row.corrected, word)
            && matches!(row.status, Some(Status::Learned | Status::Candidate))
        {
            changed += conn.execute(
                "UPDATE learned_corrections SET status = ?1, updated_at = ?2,
                 replace = CASE WHEN replace IN (?4, ?5) THEN '' ELSE replace END
                 WHERE id = ?3",
                params![
                    Status::Rejected.as_str(),
                    now,
                    row.id,
                    REPLACE_ON,
                    REPLACE_CAPITALISED
                ],
            )?;
        }
    }
    Ok(changed)
}

/// Replacement states in the `replace` column: on (ignoring capitals), on
/// for the capitalised form only, taken back by the user, or ambiguous
/// with another for the same old side. The last two are for good.
const REPLACE_ON: &str = "on";
const REPLACE_CAPITALISED: &str = "capitalised";
const REPLACE_UNDONE: &str = "undone";
const REPLACE_AMBIGUOUS: &str = "ambiguous";

/// The replacements to make, most recent first: learned pairs whose
/// replacement is on.
pub fn replacement_rules(conn: &Connection) -> Result<Vec<Rule>> {
    Ok(rows(conn)?
        .into_iter()
        .filter(|r| r.status == Some(Status::Learned))
        .filter_map(|r| {
            let matching = match r.replace.as_str() {
                REPLACE_ON => Match::AnyCase,
                REPLACE_CAPITALISED => Match::Capitalised,
                _ => return None,
            };
            Some(Rule {
                from: r.heard,
                to: r.corrected,
                matching,
            })
        })
        .collect())
}
/// Takes back the replacement of `from` by `to` for good: the user changed
/// its output back. The word stays learned. Returns how many rows changed.
pub fn undo_replacement(conn: &Connection, rule: &Rule, now: i64) -> Result<usize> {
    let mut changed = 0;
    for row in rows(conn)? {
        if same_word(&row.heard, &rule.from) && same_word(&row.corrected, &rule.to) {
            changed += conn.execute(
                "UPDATE learned_corrections SET replace = ?1, updated_at = ?2 WHERE id = ?3",
                params![REPLACE_UNDONE, now, row.id],
            )?;
        }
    }
    Ok(changed)
}

/// Deletes the pairs and candidates (the history they came from was
/// cleared); learned and rejected words stay.
pub fn forget_unlearned(conn: &Connection) -> Result<usize> {
    Ok(conn.execute(
        "DELETE FROM learned_corrections WHERE status IN ('pair', 'candidate')",
        [],
    )?)
}

/// The learned words, most recently learned or confirmed first, one per
/// word (ignoring case).
pub fn learned_words(conn: &Connection) -> Result<Vec<LearnedWord>> {
    let mut stmt = conn.prepare(
        "SELECT corrected, heard, updated_at FROM learned_corrections
         WHERE status = 'learned' ORDER BY updated_at DESC, id DESC",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(LearnedWord {
            word: row.get(0)?,
            heard: row.get(1)?,
            learned_at: row.get(2)?,
        })
    })?;
    let mut out: Vec<LearnedWord> = Vec::new();
    for row in rows {
        let row = row?;
        if !out.iter().any(|w| same_word(&w.word, &row.word)) {
            out.push(row);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        ensure_table(&conn).unwrap();
        ensure_table(&conn).unwrap(); // twice is fine
        conn
    }

    fn words(conn: &Connection) -> Vec<String> {
        learned_words(conn)
            .unwrap()
            .into_iter()
            .map(|w| w.word)
            .collect()
    }

    fn count(conn: &Connection) -> i64 {
        conn.query_row("SELECT COUNT(*) FROM learned_corrections", [], |r| r.get(0))
            .unwrap()
    }

    #[test]
    fn learned_at_once() {
        let conn = db();
        let status = record(&conn, Some(1), "Jeff", "Jev", Verdict::Learn, None, 100).unwrap();
        assert_eq!(status, Some(Status::Learned));
        let learned = learned_words(&conn).unwrap();
        assert_eq!(
            learned,
            [LearnedWord {
                word: "Jev".into(),
                heard: "Jeff".into(),
                learned_at: 100
            }]
        );
    }

    #[test]
    fn a_candidate_is_learned_on_the_second_sighting_ignoring_case() {
        let conn = db();
        assert_eq!(
            record(
                &conn,
                Some(1),
                "collab",
                "Colab",
                Verdict::Candidate,
                None,
                100
            )
            .unwrap(),
            Some(Status::Candidate)
        );
        assert!(words(&conn).is_empty());
        assert_eq!(
            record(
                &conn,
                Some(2),
                "Collab",
                "colab",
                Verdict::Candidate,
                None,
                200
            )
            .unwrap(),
            Some(Status::Learned)
        );
        assert_eq!(words(&conn), ["colab"]);
        assert_eq!(count(&conn), 1);
        let seen: i64 = conn
            .query_row("SELECT seen_count FROM learned_corrections", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(seen, 2);
    }

    #[test]
    fn everyday_words_are_stored_as_pairs_or_dropped() {
        let conn = db();
        record(
            &conn,
            Some(1),
            "their",
            "there",
            Verdict::PairOnly,
            None,
            100,
        )
        .unwrap();
        record(
            &conn,
            Some(2),
            "their",
            "there",
            Verdict::PairOnly,
            None,
            200,
        )
        .unwrap();
        assert_eq!(
            record(&conn, Some(3), "big", "large", Verdict::Drop, None, 300).unwrap(),
            None
        );
        assert!(words(&conn).is_empty());
        assert_eq!(count(&conn), 1);
    }

    #[test]
    fn unlearned_and_removed_words_are_rejected_for_good() {
        let conn = db();
        record(&conn, Some(1), "Jeff", "Jev", Verdict::Learn, None, 100).unwrap();
        record(&conn, Some(2), "Kuber", "Kube", Verdict::Learn, None, 200).unwrap();
        assert_eq!(words(&conn), ["Kube", "Jev"]);
        // Un-learned by a correction back.
        assert_eq!(reject(&conn, "jev", 300).unwrap(), 1);
        assert_eq!(words(&conn), ["Kube"]);
        // Removed in Settings.
        assert_eq!(reject(&conn, "Kube", 400).unwrap(), 1);
        assert!(words(&conn).is_empty());
        for (heard, word) in [("Kuber", "Kube"), ("Jeff", "Jev")] {
            assert_eq!(
                record(&conn, Some(5), heard, word, Verdict::Learn, None, 500).unwrap(),
                Some(Status::Rejected)
            );
        }
        assert!(words(&conn).is_empty());
    }

    #[test]
    fn confirming_moves_a_word_to_the_front() {
        let conn = db();
        record(&conn, Some(1), "Jeff", "Jev", Verdict::Learn, None, 100).unwrap();
        record(&conn, Some(2), "collab", "Colab", Verdict::Learn, None, 200).unwrap();
        record(&conn, Some(3), "Jeff", "Jev", Verdict::Candidate, None, 300).unwrap();
        assert_eq!(words(&conn), ["Jev", "Colab"]);
    }

    #[test]
    fn a_rejected_word_is_not_learned_again_through_another_pair() {
        let conn = db();
        record(&conn, Some(1), "Jeff", "Jev", Verdict::Learn, None, 100).unwrap();
        // An older candidate for the same word, from another pair.
        record(&conn, Some(2), "Jab", "Jev", Verdict::Candidate, None, 150).unwrap();
        reject(&conn, "JEV", 200).unwrap();
        assert!(is_rejected(&conn, "jev").unwrap());
        // The candidate's second sighting, and a new pair, both stay out.
        assert_eq!(
            record(&conn, Some(3), "Jab", "Jev", Verdict::Candidate, None, 300).unwrap(),
            Some(Status::Rejected)
        );
        assert_eq!(
            record(&conn, Some(4), "Jaff", "jev", Verdict::Learn, None, 400).unwrap(),
            Some(Status::Rejected)
        );
        assert!(words(&conn).is_empty());
    }

    #[test]
    fn words_compare_with_unicode_case() {
        let conn = db();
        record(
            &conn,
            Some(1),
            "Ozil",
            "Özil",
            Verdict::Candidate,
            None,
            100,
        )
        .unwrap();
        assert_eq!(
            record(
                &conn,
                Some(2),
                "OZIL",
                "özil",
                Verdict::Candidate,
                None,
                200
            )
            .unwrap(),
            Some(Status::Learned)
        );
        assert_eq!(count(&conn), 1);
        reject(&conn, "ÖZIL", 300).unwrap();
        assert!(words(&conn).is_empty());
        assert!(is_rejected(&conn, "özil").unwrap());
    }

    #[test]
    fn a_table_from_before_replacements_gets_the_column() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE learned_corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                history_id INTEGER,
                heard TEXT NOT NULL,
                corrected TEXT NOT NULL,
                status TEXT NOT NULL,
                seen_count INTEGER NOT NULL DEFAULT 1,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
            );
            INSERT INTO learned_corrections
                (heard, corrected, status, seen_count, created_at, updated_at)
                VALUES ('Jeff', 'Jev', 'learned', 1, 1, 1);",
        )
        .unwrap();
        ensure_table(&conn).unwrap();
        ensure_table(&conn).unwrap();
        record(
            &conn,
            Some(2),
            "jeff",
            "Jev",
            Verdict::Learn,
            Some(Match::AnyCase),
            100,
        )
        .unwrap();
        assert_eq!(
            replacement_rules(&conn).unwrap(),
            [Rule {
                from: "Jeff".into(),
                to: "Jev".into(),
                matching: Match::AnyCase,
            }]
        );
    }
}
