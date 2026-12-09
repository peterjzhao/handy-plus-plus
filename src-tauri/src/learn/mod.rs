//! Handy++: learning from the fixes the user types right after a dictation
//! is pasted.
//!
//! After a key-press dictation is pasted, the field it went into is watched
//! for a while (macOS Accessibility, under the screen capture's rules). When
//! the watch ends, each word swapped in place of pasted words goes to the
//! recording check: the dictation's recording is transcribed again with the
//! new words offered first. A name or rare term is learned when the
//! recording confirms it or it sounds like the old word by spelling: it goes
//! to the speech model with every later dictation, after the custom words. Learned words are never forced into a transcript the
//! way custom words are. A name fixed the same way twice becomes a
//! replacement: later key-press dictations get it written in, until the
//! user changes it back once.
//!
//! - `edit`: word diff, shape of an edit, rare-term and sound tests.
//! - `span`: finding the pasted text in a field and following it.
//! - `watch`: when to read the field and which version to judge.
//! - `judge`: the decision for each swap, statuses, vocabulary order.
//! - `replace`: fixes made twice, written in for the user from then on.
//! - `store`: the `learned_corrections` table.
//! - `observe`: every edit seen, saved as a training pair on the history row
//!   (`observed_text`), whether or not a word was learned from it.
//!
//! Field text lives only in memory during the watch, apart from the edit
//! saved with the dictation. Logs carry counts and outcomes, never text.

pub mod edit;
pub mod judge;
pub mod observe;
pub mod replace;
pub mod span;
pub mod store;
pub mod watch;

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use log::{info, warn};
use rusqlite::Connection;
use tauri::{AppHandle, Manager};

use crate::context::collector::{FieldRead, FocusedField};
use crate::context::DictationContext;
use crate::managers::transcription::context::ContextInput;
use crate::managers::transcription::TranscriptionManager;
use crate::settings::{get_settings, AppSettings, PasteMethod};
use judge::{judge, learned_vocabulary, Decision, RecordingCheck, Retranscribe, Verdict};
use observe::{observed_edit, retype_fits, ObservedVerdict};
use store::LearnedWord;
use watch::{run_watch, FieldReader, Want, WatchChecks, WatchClock, WatchEnd, WatchLimits};

/// How long the recording check waits for dictation to finish before giving up.
const CHECK_WAIT: Duration = Duration::from_secs(120);
/// How often a waiting recording check looks again.
const CHECK_POLL: Duration = Duration::from_millis(100);
/// How long the engine must have been left alone before a check runs.
const QUIET_BEFORE_CHECK: Duration = Duration::from_millis(1_500);
/// Longest recording checked (16 kHz samples); longer ones are not checked.
const MAX_CHECK_SAMPLES: usize = 30 * 16_000;

/// What was learned, kept in the history database, with the learned list in
/// memory for each dictation's vocabulary.
pub struct Learner {
    db_path: PathBuf,
    /// The learned words, most recently learned or confirmed first.
    learned: Mutex<Vec<String>>,
    /// The replacements to make, compiled when the list is read.
    rules: Mutex<replace::Rules>,
    /// The dictation session of the current watch; one watch at a time.
    watching: AtomicU64,
}

/// Where a dictation's text comes from. Replacements are made in key-press
/// dictations only, never in a History retry or a transcribed file (those
/// paths do not call [`Learner::replace`]; the variants name the rule).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub enum TextSource {
    KeyPress,
    Retry,
    File,
}

impl Learner {
    /// `db_path`: the history database (its table is made by the history
    /// migration).
    pub fn new(db_path: PathBuf) -> Arc<Self> {
        let learner = Arc::new(Self {
            db_path,
            learned: Mutex::new(Vec::new()),
            rules: Mutex::new(replace::Rules::default()),
            watching: AtomicU64::new(0),
        });
        learner.refresh();
        learner
    }

    fn connection(&self) -> Result<Connection> {
        let conn = Connection::open(&self.db_path)?;
        store::ensure_table(&conn)?;
        Ok(conn)
    }

    fn refresh(&self) {
        let read = self.connection().and_then(|conn| {
            let words = store::learned_words(&conn)?
                .into_iter()
                .map(|w| w.word)
                .collect();
            Ok((words, store::replacement_rules(&conn)?))
        });
        let (words, rules) = read.unwrap_or_else(|e| {
            warn!("Could not read the learned words: {e}");
            (Vec::new(), Vec::new())
        });
        *self.learned.lock().unwrap_or_else(|e| e.into_inner()) = words;
        *self.rules.lock().unwrap_or_else(|e| e.into_inner()) = replace::Rules::new(rules);
    }

    /// Makes the learned replacements in a dictation's text, right after the
    /// custom words. Key-press dictations only, and only where the fix
    /// could be watched ([`should_watch`]: the setting and screen context
    /// on, the dictation's capture not refused, macOS): where a replacement
    /// could not be seen and taken back, it is not made. Returns the text
    /// and the replacements made.
    pub fn replace(
        &self,
        text: &str,
        settings: &AppSettings,
        context: &DictationContext,
        source: TextSource,
    ) -> (String, Vec<replace::Rule>) {
        if source != TextSource::KeyPress || !should_watch(settings, context) {
            return (text.to_string(), Vec::new());
        }
        self.rules
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .apply(text)
    }

    fn learned(&self) -> Vec<String> {
        self.learned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// The learned words a dictation sends to the speech model, after the
    /// custom words: none while the setting is off.
    pub fn vocabulary(&self, settings: &AppSettings) -> Vec<String> {
        if !settings.learn_from_corrections {
            return Vec::new();
        }
        learned_vocabulary(&self.learned(), &settings.custom_words)
    }

    pub fn learned_words(&self) -> Result<Vec<LearnedWord>> {
        store::learned_words(&self.connection()?)
    }

    /// Removes `word` from the learned list for good.
    pub fn remove(&self, word: &str) -> Result<()> {
        store::reject(&self.connection()?, word, chrono::Utc::now().timestamp())?;
        self.refresh();
        Ok(())
    }

    /// Stores what one watch decided. Returns the counts for the log line.
    /// One transaction: un-learning and recording land together or not at
    /// all. The in-memory list is refreshed either way.
    fn apply(&self, history_id: i64, decisions: &[Decision]) -> Result<Counts> {
        let result = self.apply_in_transaction(history_id, decisions);
        self.refresh();
        result
    }

    fn apply_in_transaction(&self, history_id: i64, decisions: &[Decision]) -> Result<Counts> {
        let mut conn = self.connection()?;
        let tx = conn.transaction()?;
        let conn = &*tx;
        let now = chrono::Utc::now().timestamp();
        let mut counts = Counts {
            replacements: decisions.len(),
            ..Counts::default()
        };
        // One dictation is one sighting of a pair, however often it was fixed.
        let mut seen: Vec<(String, String)> = Vec::new();
        for d in decisions {
            if let Some(rule) = &d.undoes {
                counts.undone += store::undo_replacement(conn, rule, now)?;
                continue;
            }
            let pair = (
                d.replacement.heard_phrase().to_lowercase(),
                d.replacement.said_phrase().to_lowercase(),
            );
            if seen.contains(&pair) {
                continue;
            }
            seen.push(pair);
            match d.check {
                RecordingCheck::Agrees => counts.confirmed += 1,
                RecordingCheck::Disagrees => counts.not_confirmed += 1,
                RecordingCheck::NotChecked => counts.not_checked += 1,
            }
            if let Some(word) = &d.unlearn {
                counts.unlearned += store::reject(conn, word, now)?;
            }
            let status = store::record(
                conn,
                Some(history_id),
                &d.replacement.heard_phrase(),
                &d.replacement.said_phrase(),
                d.verdict,
                d.replaceable,
                now,
            )?;
            match status {
                Some(judge::Status::Learned) => counts.learned += 1,
                Some(judge::Status::Candidate) => counts.candidates += 1,
                Some(judge::Status::Pair) => counts.pairs += 1,
                Some(judge::Status::Rejected) => counts.rejected += 1,
                None => {
                    counts.dropped += 1;
                    if d.check == RecordingCheck::NotChecked && d.verdict == Verdict::Drop {
                        counts.dropped_unchecked += 1;
                    }
                }
            }
        }
        tx.commit()?;
        Ok(counts)
    }
}

#[derive(Debug, Default)]
struct Counts {
    replacements: usize,
    confirmed: usize,
    not_confirmed: usize,
    not_checked: usize,
    learned: usize,
    candidates: usize,
    pairs: usize,
    dropped: usize,
    rejected: usize,
    unlearned: usize,
    undone: usize,
    /// Swaps dropped that needed the recording check, which could not run.
    dropped_unchecked: usize,
}

impl Counts {
    /// What the learner made of the watch's edit, the most it did first.
    fn verdict(&self) -> ObservedVerdict {
        if self.learned > 0 {
            ObservedVerdict::Learned
        } else if self.candidates > 0 {
            ObservedVerdict::Candidate
        } else if self.pairs > 0 {
            ObservedVerdict::Pair
        } else if self.undone > 0 {
            ObservedVerdict::Undone
        } else if self.rejected > 0 {
            ObservedVerdict::Rejected
        } else if self.dropped_unchecked > 0 {
            ObservedVerdict::Unchecked
        } else {
            ObservedVerdict::NotAFix
        }
    }
}

/// A key-press dictation that was just pasted.
pub struct PastedDictation {
    pub history_id: i64,
    /// The text as pasted (after post-processing and the user's hook).
    pub pasted: String,
    /// Its recording session.
    pub session: u64,
    /// The screen context taken at its key press.
    pub context: DictationContext,
    /// The replacements made in it.
    pub replaced: Vec<replace::Rule>,
}

/// Whether a pasted dictation is watched: macOS only, the setting and screen
/// context both on, something pasted, and the dictation's own screen capture
/// not refused.
pub fn should_watch(settings: &AppSettings, context: &DictationContext) -> bool {
    cfg!(target_os = "macos")
        && settings.learn_from_corrections
        && settings.context_enabled
        && settings.paste_method != PasteMethod::None
        && context.skipped.is_none()
}

/// Starts watching the field `dictation` was pasted into, ending any watch
/// before it. Does nothing unless [`should_watch`].
pub fn after_paste(app: &AppHandle, dictation: PastedDictation) {
    let settings = get_settings(app);
    if !should_watch(&settings, &dictation.context) || dictation.pasted.trim().is_empty() {
        return;
    }
    let Some(learner) = app.try_state::<Arc<Learner>>().map(|l| Arc::clone(&l)) else {
        return;
    };
    learner.watching.store(dictation.session, Ordering::SeqCst);
    let app = app.clone();
    let spawned = std::thread::Builder::new()
        .name("correction-watch".into())
        .spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                watch_and_learn(&app, &learner, dictation, &settings)
            }));
            if result.is_err() {
                warn!("correction watch: panicked; nothing learned");
            }
        });
    if let Err(e) = spawned {
        warn!("correction watch: could not start ({e})");
    }
}

struct RealClock(Instant);

impl WatchClock for RealClock {
    fn elapsed(&self) -> Duration {
        self.0.elapsed()
    }
    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}

struct Field(FocusedField);

impl FieldReader for Field {
    fn read(&mut self, want: Want) -> FieldRead {
        self.0.read(want)
    }
}

fn watch_and_learn(
    app: &AppHandle,
    learner: &Learner,
    dictation: PastedDictation,
    settings: &AppSettings,
) {
    let PastedDictation {
        history_id,
        pasted,
        session,
        context,
        replaced,
    } = dictation;
    let mut field = Field(FocusedField::new(
        settings.context_excluded_apps.clone(),
        context.bundle_id.clone(),
    ));
    let clock = RealClock(Instant::now());
    let superseded = || {
        crate::actions::current_recording_session() != session
            || learner.watching.load(Ordering::SeqCst) != session
    };
    // The switch and the app's exclusion are looked at again before every
    // read, so turning either on stops a running watch.
    let bundle = context.bundle_id.clone().unwrap_or_default();
    let allowed = || {
        let now = get_settings(app);
        should_watch(&now, &context)
            && !crate::context::collector::is_excluded_bundle(&bundle, &now.context_excluded_apps)
    };
    let learning = Learning {
        app,
        learner,
        history_id,
        pasted: &pasted,
        replaced: &replaced,
        settings,
    };
    std::thread::scope(|scope| {
        // A rewrite is judged at once, as when the watch ended there; the
        // watch goes on only for the edit it saves.
        let on_rewrite = |judged: &str| {
            let judged = judged.to_string();
            let context = context.clone();
            let learning = &learning;
            let spawned = std::thread::Builder::new()
                .name("correction-judge".into())
                .spawn_scoped(scope, move || {
                    learning.learn(&judged, context, false, "rewritten")
                });
            if let Err(e) = spawned {
                warn!("correction watch: could not start judging ({e})");
            }
        };
        let result = run_watch(
            &mut field,
            &clock,
            WatchChecks {
                new_dictation: &superseded,
                allowed: &allowed,
                on_rewrite: &on_rewrite,
            },
            &pasted,
            WatchLimits::default(),
        );
        drop(field);
        let end = end_words(result.end);
        let Some(judged) = result.judged.as_deref() else {
            info!("correction watch: ended, {end}");
            return;
        };
        // The edit is saved before the recording check, which may wait for
        // a while; its verdict follows once the check is done.
        let saved = edit_to_save(
            &pasted,
            judged,
            &result,
            should_watch(&get_settings(app), &context),
        )
        .filter(|(text, verdict)| save_observed(app, history_id, text, *verdict));
        let saved_words = match &saved {
            Some((text, _)) => format!("; edit of {} chars saved", text.chars().count()),
            None => String::new(),
        };
        if result.rewritten {
            info!("correction watch: rewritten, then {end}{saved_words}");
            return;
        }
        let pending = saved.is_some_and(|(_, v)| v == ObservedVerdict::Pending);
        learning.learn(
            judged,
            context.clone(),
            pending,
            &format!("{end}{saved_words}"),
        );
    });
}

/// What judging one watched dictation needs.
struct Learning<'a> {
    app: &'a AppHandle,
    learner: &'a Learner,
    history_id: i64,
    pasted: &'a str,
    replaced: &'a [replace::Rule],
    settings: &'a AppSettings,
}

impl Learning<'_> {
    /// Judges `judged` against the paste, stores what is learned and, when
    /// `verdict_due`, the saved edit's verdict. `end` heads the log line.
    fn learn(&self, judged: &str, context: DictationContext, verdict_due: bool, end: &str) {
        let mut recording = Recording {
            app: self.app,
            learner: self.learner,
            history_id: self.history_id,
            context,
            settings: self.settings,
        };
        let decisions = judge(
            self.pasted,
            judged,
            &self.learner.learned(),
            self.replaced,
            &mut recording,
        );
        if decisions.is_empty() {
            if verdict_due {
                set_observed_verdict(self.app, self.history_id, ObservedVerdict::NotAFix);
            }
            info!("correction watch: {end}, no replacement");
            return;
        }
        match self.learner.apply(self.history_id, &decisions) {
            Ok(c) => {
                if verdict_due {
                    set_observed_verdict(self.app, self.history_id, c.verdict());
                }
                info!(
                    "correction watch: {end}, {} replacement(s); recording confirmed {}, not {}, unchecked {}; {} learned, {} candidate(s), {} pair(s), {} dropped, {} rejected before, {} unlearned, {} replacement(s) undone",
                    c.replacements,
                    c.confirmed,
                    c.not_confirmed,
                    c.not_checked,
                    c.learned,
                    c.candidates,
                    c.pairs,
                    c.dropped,
                    c.rejected,
                    c.unlearned,
                    c.undone
                )
            }
            Err(e) => warn!("correction watch: {end}, could not store the outcome ({e})"),
        }
    }
}

/// The edit a watch saves, and the verdict it is saved with: `Rewritten`
/// when it is not the text judged (a rewrite), otherwise `Pending` until
/// the learner is done. Nothing when the switch is off, [`observed_edit`]
/// finds no edit, or a whole-field paste was retyped to a length
/// [`retype_fits`] refuses (likely the next message in a chat box).
fn edit_to_save(
    pasted: &str,
    judged: &str,
    result: &watch::WatchResult,
    allowed: bool,
) -> Option<(String, ObservedVerdict)> {
    if !allowed {
        return None;
    }
    let text = observed_edit(pasted, result.observed.as_deref()?)?;
    if result.whole_field && result.rewritten && !retype_fits(pasted, &text) {
        return None;
    }
    let verdict = if result.rewritten || text != judged.trim() {
        ObservedVerdict::Rewritten
    } else {
        ObservedVerdict::Pending
    };
    Some((text, verdict))
}

/// Saves the watch's edit on the dictation's history row. `false` when it
/// could not be stored (logged without the text).
fn save_observed(app: &AppHandle, history_id: i64, text: &str, verdict: ObservedVerdict) -> bool {
    let hm = app.state::<Arc<crate::managers::history::HistoryManager>>();
    match hm.set_observed(history_id, text, verdict) {
        Ok(()) => true,
        Err(e) => {
            warn!("correction watch: could not save the edit ({e})");
            false
        }
    }
}

fn set_observed_verdict(app: &AppHandle, history_id: i64, verdict: ObservedVerdict) {
    let hm = app.state::<Arc<crate::managers::history::HistoryManager>>();
    if let Err(e) = hm.set_observed_verdict(history_id, verdict) {
        warn!("correction watch: could not save the edit's verdict ({e})");
    }
}

fn end_words(end: WatchEnd) -> &'static str {
    match end {
        WatchEnd::NotReadable => "field not readable",
        WatchEnd::NotFound => "pasted text not found",
        WatchEnd::FocusLeft => "focus left",
        WatchEnd::AnchorsGone => "sent or cleared",
        WatchEnd::TimeUp => "time up",
        WatchEnd::NewDictation => "new dictation",
        WatchEnd::Refused => "refused",
        WatchEnd::SlowReads => "slow reads",
        WatchEnd::TurnedOff => "turned off",
    }
}

/// The dictation's saved recording, transcribed again for the recording
/// check: the same gate, screen context and learned words as the
/// dictation, plus the words asked about first. Writes no history, pastes
/// nothing, raises no notice, never loads a model.
struct Recording<'a> {
    app: &'a AppHandle,
    learner: &'a Learner,
    history_id: i64,
    context: DictationContext,
    settings: &'a AppSettings,
}

impl Retranscribe for Recording<'_> {
    fn transcribe_with_first(&mut self, first: &[String]) -> Option<String> {
        let tm = Arc::clone(&self.app.state::<Arc<TranscriptionManager>>());
        let busy = || crate::tray::dictation_in_progress(self.app) || tm.job_active();
        if !wait_for_quiet(
            &busy,
            &crate::actions::current_recording_session,
            &RealClock(Instant::now()),
            CheckTiming::default(),
        ) || !tm.is_model_loaded()
        {
            return None;
        }
        let hm = self
            .app
            .state::<Arc<crate::managers::history::HistoryManager>>();
        let entry = tauri::async_runtime::block_on(hm.get_entry_by_id(self.history_id))
            .ok()
            .flatten()?;
        let path = hm.get_audio_file_path(&entry.file_name);
        if !path.exists() {
            return None;
        }
        let samples = crate::audio_toolkit::read_wav_samples(&path).ok()?;
        if samples.is_empty() || samples.len() > MAX_CHECK_SAMPLES {
            return None;
        }
        let samples = crate::managers::transcription_jobs::gate_for_retry(self.app, samples);
        // Gating takes a moment; a dictation that began meanwhile goes first.
        if busy() {
            return None;
        }
        let input = ContextInput {
            context: self.context.clone(),
            lead_vocabulary: first
                .iter()
                .map(|w| crate::context::prompt::sanitize(w))
                .collect(),
            extra_vocabulary: self.learner.vocabulary(self.settings),
            include_prose: self.settings.context_prose,
            ..Default::default()
        };
        tm.decode_for_check(samples, entry.language, input)
    }
}

/// When a recording check may run.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CheckTiming {
    /// How long no dictation or background job must have run.
    pub quiet: Duration,
    /// Give up after this long.
    pub limit: Duration,
    pub poll: Duration,
}

impl Default for CheckTiming {
    fn default() -> Self {
        Self {
            quiet: QUIET_BEFORE_CHECK,
            limit: CHECK_WAIT,
            poll: CHECK_POLL,
        }
    }
}

/// Waits until nothing has used the engine for `timing.quiet`: no
/// dictation in progress, no background job, and no new dictation started
/// (`session` changing) in that time. A dictation that starts is waited
/// out. `false` when `timing.limit` passes first.
pub(crate) fn wait_for_quiet(
    busy: &dyn Fn() -> bool,
    session: &dyn Fn() -> u64,
    clock: &dyn WatchClock,
    timing: CheckTiming,
) -> bool {
    let mut seen = session();
    let mut quiet_since = clock.elapsed();
    loop {
        let now = clock.elapsed();
        let current = session();
        if busy() || current != seen {
            seen = current;
            quiet_since = now;
        } else if now.saturating_sub(quiet_since) >= timing.quiet {
            return true;
        }
        if now >= timing.limit {
            return false;
        }
        clock.sleep(timing.poll);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use edit::Shape;
    use judge::Verdict;
    use replace::Match;

    #[test]
    fn nothing_runs_with_the_setting_off_or_off_macos() {
        let mut settings = crate::settings::get_default_settings();
        let ctx = DictationContext::default();
        assert_eq!(should_watch(&settings, &ctx), cfg!(target_os = "macos"));
        settings.learn_from_corrections = false;
        assert!(!should_watch(&settings, &ctx));
        settings.learn_from_corrections = true;
        settings.context_enabled = false;
        assert!(!should_watch(&settings, &ctx));
        settings.context_enabled = true;
        let refused = DictationContext::skipped(crate::context::SkipReason::SecureField);
        assert!(!should_watch(&settings, &refused));
    }

    #[test]
    fn the_learned_vocabulary_follows_the_setting() {
        let dir = std::env::temp_dir().join(format!(
            "handy-learn-test-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let learner = Learner::new(dir.join("history.db"));
        let conn = learner.connection().unwrap();
        store::record(&conn, Some(1), "Jeff", "Jev", Verdict::Learn, None, 100).unwrap();
        learner.refresh();
        let mut settings = crate::settings::get_default_settings();
        assert_eq!(learner.vocabulary(&settings), ["Jev"]);
        settings.learn_from_corrections = false;
        assert!(learner.vocabulary(&settings).is_empty());
        learner.remove("jev").unwrap();
        settings.learn_from_corrections = true;
        assert!(learner.vocabulary(&settings).is_empty());
        assert!(learner.learned_words().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct TestClock(std::cell::Cell<Duration>);

    impl WatchClock for TestClock {
        fn elapsed(&self) -> Duration {
            self.0.get()
        }
        fn sleep(&self, d: Duration) {
            self.0.set(self.0.get() + d);
        }
    }

    #[test]
    fn a_check_waits_out_a_dictation_then_runs_when_quiet() {
        let clock = TestClock(Default::default());
        // A dictation runs for the first 3 s, then the engine is quiet.
        let busy = || clock.elapsed() < Duration::from_secs(3);
        assert!(wait_for_quiet(&busy, &|| 7, &clock, CheckTiming::default()));
        assert!(clock.elapsed() >= Duration::from_millis(4_400));
    }

    #[test]
    fn a_new_dictation_restarts_the_quiet_time() {
        let clock = TestClock(Default::default());
        // A new session starts at 1 s (and is over at once).
        let session = || {
            if clock.elapsed() < Duration::from_secs(1) {
                1
            } else {
                2
            }
        };
        assert!(wait_for_quiet(
            &|| false,
            &session,
            &clock,
            CheckTiming::default()
        ));
        assert!(clock.elapsed() >= Duration::from_millis(2_500));
    }

    #[test]
    fn a_check_gives_up_when_the_engine_stays_busy() {
        let clock = TestClock(Default::default());
        assert!(!wait_for_quiet(
            &|| true,
            &|| 1,
            &clock,
            CheckTiming::default()
        ));
        assert!(clock.elapsed() >= CHECK_WAIT);
    }

    fn decision(heard: &str, said: &str, verdict: Verdict, unlearn: Option<&str>) -> Decision {
        let Shape::Edits(mut r) =
            edit::shape(&format!("ask {heard} now"), &format!("ask {said} now"))
        else {
            panic!("not an edit");
        };
        Decision {
            replacement: r.remove(0),
            verdict,
            check: RecordingCheck::Agrees,
            unlearn: unlearn.map(str::to_string),
            replaceable: Some(Match::AnyCase),
            undoes: None,
        }
    }

    fn temp_learner(name: &str) -> (Arc<Learner>, PathBuf) {
        let dir = std::env::temp_dir().join(format!("handy-learn-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        (Learner::new(dir.join("history.db")), dir)
    }

    fn on() -> AppSettings {
        AppSettings {
            learn_from_corrections: true,
            context_enabled: true,
            ..crate::settings::get_default_settings()
        }
    }

    /// The learner's replacement of `text` in a key-press dictation whose
    /// fix can be watched.
    fn replaced(learner: &Learner, text: &str) -> String {
        learner
            .replace(
                text,
                &on(),
                &DictationContext::default(),
                TextSource::KeyPress,
            )
            .0
    }

    /// A watch: `pasted` edited into `now`, judged with a recording that
    /// agrees, and stored for history entry `entry`.
    fn watched(learner: &Learner, entry: i64, pasted: &str, now: &str, fired: &[replace::Rule]) {
        let mut rec = judge::tests::FakeRecording::says(now);
        let decisions = judge(pasted, now, &learner.learned(), fired, &mut rec);
        learner.apply(entry, &decisions).unwrap();
    }

    #[test]
    fn a_replacement_comes_only_from_a_second_dictation() {
        if !cfg!(target_os = "macos") {
            return;
        }
        let (learner, dir) = temp_learner("second");
        let pasted = "Tell Kaitlin that Kaitlin is late";
        let now = "Tell Kaitlynn that Kaitlynn is late";
        // Fixed in both places of one dictation: one sighting.
        watched(&learner, 1, pasted, now, &[]);
        assert_eq!(learner.learned(), ["Kaitlynn"]);
        assert_eq!(replaced(&learner, "ask Kaitlin now"), "ask Kaitlin now");
        // The same entry again is no new sighting either.
        watched(&learner, 1, pasted, now, &[]);
        assert_eq!(replaced(&learner, "ask Kaitlin now"), "ask Kaitlin now");
        // Another pair for the same word does not count.
        watched(&learner, 2, "ask Caitlin now", "ask Kaitlynn now", &[]);
        assert_eq!(replaced(&learner, "ask Kaitlin now"), "ask Kaitlin now");
        // A second dictation does.
        watched(
            &learner,
            3,
            "please ask Kaitlin",
            "please ask Kaitlynn",
            &[],
        );
        let (out, fired) = learner.replace(
            "ask kaitlin now",
            &on(),
            &DictationContext::default(),
            TextSource::KeyPress,
        );
        assert_eq!(out, "ask Kaitlynn now");
        assert_eq!(fired.len(), 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_replacement_fires_only_where_its_fix_could_be_watched() {
        if !cfg!(target_os = "macos") {
            return;
        }
        let (learner, dir) = temp_learner("where");
        let jeff = || decision("Kaitlin", "Kaitlynn", Verdict::Learn, None);
        learner.apply(1, &[jeff()]).unwrap();
        learner.apply(2, &[jeff()]).unwrap();
        let said = "ask Kaitlin now";
        assert_eq!(replaced(&learner, said), "ask Kaitlynn now");
        let ctx = DictationContext::default();
        for source in [TextSource::Retry, TextSource::File] {
            assert_eq!(learner.replace(said, &on(), &ctx, source).0, said);
        }
        let learn_off = AppSettings {
            learn_from_corrections: false,
            ..on()
        };
        let context_off = AppSettings {
            context_enabled: false,
            ..on()
        };
        for settings in [learn_off, context_off] {
            assert_eq!(
                learner
                    .replace(said, &settings, &ctx, TextSource::KeyPress)
                    .0,
                said
            );
        }
        let refused = DictationContext::skipped(crate::context::types::SkipReason::ExcludedApp);
        assert_eq!(
            learner
                .replace(said, &on(), &refused, TextSource::KeyPress)
                .0,
            said
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_everyday_name_is_replaced_only_where_capitalised() {
        if !cfg!(target_os = "macos") {
            return;
        }
        let (learner, dir) = temp_learner("frank");
        watched(
            &learner,
            1,
            "Can you ask Frank about it?",
            "Can you ask Franck about it?",
            &[],
        );
        watched(&learner, 2, "I met Frank today", "I met Franck today", &[]);
        assert_eq!(
            replaced(&learner, "To be frank, ask Frank. Frank knows"),
            "To be frank, ask Franck. Frank knows"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_fix_that_may_not_replace_stays_a_hint_after_two_sightings() {
        if !cfg!(target_os = "macos") {
            return;
        }
        let (learner, dir) = temp_learner("she");
        watched(
            &learner,
            1,
            "I think she said so",
            "I think Xi said so",
            &[],
        );
        watched(&learner, 2, "and she agreed", "and Xi agreed", &[]);
        assert_eq!(learner.learned(), ["Xi"]);
        assert_eq!(
            replaced(&learner, "I think she said so"),
            "I think she said so"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_candidate_seen_twice_becomes_a_replacement() {
        if !cfg!(target_os = "macos") {
            return;
        }
        let (learner, dir) = temp_learner("candidate");
        let kuper = || decision("Cooper", "Kuper", Verdict::Candidate, None);
        learner.apply(1, &[kuper()]).unwrap();
        assert!(learner.learned().is_empty());
        learner.apply(2, &[kuper()]).unwrap();
        assert_eq!(learner.learned(), ["Kuper"]);
        assert_eq!(replaced(&learner, "ask Cooper"), "ask Kuper");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn two_replacements_for_the_same_old_side_turn_both_off() {
        if !cfg!(target_os = "macos") {
            return;
        }
        let (learner, dir) = temp_learner("ambiguous");
        let a = || decision("Kaitlin", "Kaitlynn", Verdict::Learn, None);
        let b = || decision("Kaitlin", "Katelyn", Verdict::Learn, None);
        learner.apply(1, &[a()]).unwrap();
        learner.apply(2, &[a()]).unwrap();
        assert_eq!(replaced(&learner, "ask Kaitlin"), "ask Kaitlynn");
        learner.apply(3, &[b()]).unwrap();
        learner.apply(4, &[b()]).unwrap();
        assert_eq!(replaced(&learner, "ask Kaitlin"), "ask Kaitlin");
        // For good, and both words stay learned.
        learner.apply(5, &[a()]).unwrap();
        learner.apply(6, &[a()]).unwrap();
        assert_eq!(replaced(&learner, "ask Kaitlin"), "ask Kaitlin");
        let mut words = learner.learned();
        words.sort();
        assert_eq!(words, ["Kaitlynn", "Katelyn"]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn changing_a_replacement_back_ends_it_for_good_but_keeps_the_word() {
        if !cfg!(target_os = "macos") {
            return;
        }
        let (learner, dir) = temp_learner("undo");
        let fix = || decision("Kaitlin", "Kaitlynn", Verdict::Learn, None);
        learner.apply(1, &[fix()]).unwrap();
        learner.apply(2, &[fix()]).unwrap();
        let (pasted, fired) = learner.replace(
            "ask Kaitlin now",
            &on(),
            &DictationContext::default(),
            TextSource::KeyPress,
        );
        watched(&learner, 3, &pasted, "ask Kaitlin now", &fired);
        assert_eq!(learner.learned(), ["Kaitlynn"]);
        assert_eq!(replaced(&learner, "ask Kaitlin now"), "ask Kaitlin now");
        // The same fix again never brings it back.
        learner.apply(4, &[fix()]).unwrap();
        learner.apply(5, &[fix()]).unwrap();
        assert_eq!(replaced(&learner, "ask Kaitlin now"), "ask Kaitlin now");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_edit_of_a_replacement_to_a_third_word_ends_it_and_learns_the_original_fix() {
        if !cfg!(target_os = "macos") {
            return;
        }
        let (learner, dir) = temp_learner("third");
        let fix = || decision("Kaitlin", "Kaitlynn", Verdict::Learn, None);
        learner.apply(1, &[fix()]).unwrap();
        learner.apply(2, &[fix()]).unwrap();
        let (pasted, fired) = learner.replace(
            "please ask Kaitlin now",
            &on(),
            &DictationContext::default(),
            TextSource::KeyPress,
        );
        watched(&learner, 3, &pasted, "please ask Katelyn now", &fired);
        let mut words = learner.learned();
        words.sort();
        assert_eq!(words, ["Kaitlynn", "Katelyn"], "Kaitlynn is kept");
        assert_eq!(replaced(&learner, "ask Kaitlin"), "ask Kaitlin");
        // The original fix counts as its first sighting.
        watched(&learner, 4, "so Kaitlin said", "so Katelyn said", &[]);
        assert_eq!(replaced(&learner, "ask Kaitlin"), "ask Katelyn");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn removing_the_word_in_settings_removes_its_replacement() {
        if !cfg!(target_os = "macos") {
            return;
        }
        let (learner, dir) = temp_learner("remove");
        let fix = || decision("Kaitlin", "Kaitlynn", Verdict::Learn, None);
        learner.apply(1, &[fix()]).unwrap();
        learner.apply(2, &[fix()]).unwrap();
        learner.remove("kaitlynn").unwrap();
        assert!(learner.learned().is_empty());
        assert_eq!(replaced(&learner, "ask Kaitlin now"), "ask Kaitlin now");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A watch that ended on `observed`, after a rewrite or not, in a
    /// whole field or not.
    fn ended(observed: Option<&str>, rewritten: bool, whole_field: bool) -> watch::WatchResult {
        watch::WatchResult {
            end: WatchEnd::FocusLeft,
            judged: None,
            rewritten,
            observed: observed.map(str::to_string),
            whole_field,
        }
    }

    #[test]
    fn an_edit_is_saved_whatever_it_looks_like_unless_the_switch_is_off() {
        // His case: a short dictation retyped in a field of its own.
        let pasted = "Y Z and R";
        let retyped = ended(Some("why is there an R"), true, true);
        assert_eq!(
            edit_to_save(pasted, pasted, &retyped, true),
            Some(("why is there an R".to_string(), ObservedVerdict::Rewritten))
        );
        assert_eq!(edit_to_save(pasted, pasted, &retyped, false), None);
        // The watch could not run, or saw no edit.
        assert_eq!(
            edit_to_save(pasted, pasted, &ended(None, false, true), true),
            None
        );
        let space = ended(Some("Y Z and R "), false, true);
        assert_eq!(edit_to_save(pasted, pasted, &space, true), None);
        // A swap is judged: pending until the learner is done.
        let fixed = "Can you ask Jev about it?";
        assert_eq!(
            edit_to_save(
                "Can you ask Jeff about it?",
                fixed,
                &ended(Some(fixed), false, false),
                true
            ),
            Some((fixed.to_string(), ObservedVerdict::Pending))
        );
    }

    #[test]
    fn a_whole_field_retyped_to_another_length_is_not_saved() {
        // The next message in a chat box whose send was missed.
        let pasted = "Can you ask Jeff about it?";
        for next in [
            "ok",
            "Next one is about the deploy plan and the two migrations we still owe",
        ] {
            assert_eq!(
                edit_to_save(pasted, pasted, &ended(Some(next), true, true), true),
                None,
                "{next}"
            );
            // Rewritten inside a longer field, the length is not checked.
            assert!(edit_to_save(pasted, pasted, &ended(Some(next), true, false), true).is_some());
        }
        // Known limit: a next message of about the same length can't be told
        // from a retyped dictation.
        let similar = ended(Some("Next one is about the deploy plan"), true, true);
        assert!(edit_to_save(pasted, pasted, &similar, true).is_some());
    }

    #[test]
    fn the_saved_verdict_says_what_the_learner_did() {
        let (learner, dir) = temp_learner("verdict");
        let verdict =
            |entry: i64, decisions: &[Decision]| learner.apply(entry, decisions).unwrap().verdict();
        assert_eq!(
            verdict(1, &[decision("Jeff", "Jev", Verdict::Learn, None)]),
            ObservedVerdict::Learned
        );
        assert_eq!(
            verdict(2, &[decision("Cooper", "Kuper", Verdict::Candidate, None)]),
            ObservedVerdict::Candidate
        );
        assert_eq!(
            verdict(3, &[decision("their", "there", Verdict::PairOnly, None)]),
            ObservedVerdict::Pair
        );
        assert_eq!(
            verdict(4, &[decision("big", "large", Verdict::Drop, None)]),
            ObservedVerdict::NotAFix
        );
        let mut unchecked = decision("big", "large", Verdict::Drop, None);
        unchecked.check = RecordingCheck::NotChecked;
        assert_eq!(verdict(5, &[unchecked]), ObservedVerdict::Unchecked);
        learner.remove("jev").unwrap();
        assert_eq!(
            verdict(6, &[decision("Jeff", "Jev", Verdict::Learn, None)]),
            ObservedVerdict::Rejected
        );
        let mut undo = decision("Jev", "Jeff", Verdict::Drop, None);
        undo.undoes = Some(replace::Rule {
            from: "Jeff".into(),
            to: "Jev".into(),
            matching: Match::AnyCase,
        });
        assert_eq!(verdict(7, &[undo]), ObservedVerdict::Undone);
        assert_eq!(Counts::default().verdict(), ObservedVerdict::NotAFix);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn applying_unlearns_and_records_together() {
        let dir = std::env::temp_dir().join(format!("handy-learn-apply-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let learner = Learner::new(dir.join("history.db"));
        learner
            .apply(1, &[decision("Jeff", "Jev", Verdict::Learn, None)])
            .unwrap();
        assert_eq!(learner.learned(), ["Jev"]);
        // Corrected back: Jev is un-learned and the swap back stored at once.
        let c = learner
            .apply(
                2,
                &[decision("Jev", "Jeff", Verdict::PairOnly, Some("Jev"))],
            )
            .unwrap();
        assert_eq!((c.unlearned, c.pairs), (1, 1));
        assert!(learner.learned().is_empty());
        let conn = learner.connection().unwrap();
        assert!(store::is_rejected(&conn, "jev").unwrap());
        std::fs::remove_dir_all(&dir).ok();
    }
}
