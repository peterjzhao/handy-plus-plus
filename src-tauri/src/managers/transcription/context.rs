//! On-screen context for one transcription: the snapshot taken when the
//! dictation hotkey was pressed, how it becomes engine input, and the guard
//! against the model reading that input back on silent audio.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use log::{debug, info, warn};
use serde::{Deserialize, Serialize};

use crate::context::prompt::{build_asr_context, llm_variables, sanitize};
use crate::context::{AsrContext, DictationContext, PromptOptions, SkipReason};

/// How long past its own deadline a capture may still land and be used:
/// thread start-up and hand-over, not reading time.
pub const CAPTURE_GRACE: Duration = Duration::from_millis(40);

/// Faster than anyone speaks. A read-back that needs screen terms or prose to
/// count as one clears the text only when the audio is too short to have held
/// that many words.
pub const MAX_WORDS_PER_SECOND: f64 = 5.0;

/// Where a transcription's context comes from.
#[derive(Debug, Clone, Default)]
pub enum ContextSource {
    /// No screen context: a history re-transcription or a background job.
    /// Custom words still go to the model as before.
    #[default]
    None,
    /// The snapshot of dictation session `n` (see [`ContextSlot`]).
    Dictation(u64),
    /// A context given up front, with extra engine input (the CLI evaluation path).
    Fixed(Box<ContextInput>),
}

/// A context given up front, with engine input beyond what it yields.
#[derive(Debug, Clone, Default)]
pub struct ContextInput {
    pub context: DictationContext,
    /// Terms sent before everything else, the user's custom words included
    /// (the word a correction check asks about). Already sanitised.
    pub lead_vocabulary: Vec<String>,
    /// Terms sent ahead of the screen terms, after the user's custom words.
    /// Already sanitised.
    pub extra_vocabulary: Vec<String>,
    /// Free text sent ahead of any prose from the context. Already sanitised.
    pub extra_prompt: Option<String>,
    pub include_prose: bool,
}

/// The context one transcription ran with: what was on screen, and what the
/// engine was actually sent. Stored as history's `context_json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextRecord {
    pub context: DictationContext,
    pub asr: AsrContext,
    /// The engine refused a run with this input, which was then run again
    /// with only the user's custom words.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub retried_without_context: bool,
}

/// What the model can take, from the loaded model's features.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextCaps {
    pub vocabulary: bool,
    pub prompt: bool,
}

/// The engine input for one transcription, limited to what the model takes.
///
/// A model without vocabulary support gets no vocabulary at all: the user's
/// custom words then go to the fuzzy fixer, as before, and screen terms go
/// nowhere. A model without context-prompt support gets no prompt.
pub fn asr_context_for_model(
    caps: ContextCaps,
    custom_words: &[String],
    input: &ContextInput,
) -> AsrContext {
    let mut known = input.lead_vocabulary.clone();
    for term in custom_words.iter().chain(&input.extra_vocabulary) {
        if !known.iter().any(|k| k.eq_ignore_ascii_case(term)) {
            known.push(term.clone());
        }
    }
    let built = safe_build_asr_context(
        &input.context,
        &known,
        &PromptOptions {
            include_prose: input.include_prose,
            ..Default::default()
        },
    );
    let prompt = [input.extra_prompt.clone(), built.prompt]
        .into_iter()
        .flatten()
        .filter(|p| !p.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    AsrContext {
        vocabulary: if caps.vocabulary {
            built.vocabulary
        } else {
            Vec::new()
        },
        prompt: (caps.prompt && !prompt.is_empty()).then_some(prompt),
    }
}

/// [`build_asr_context`], except that a panic inside it costs only the screen
/// context: the dictation goes on with the sanitised custom words.
pub fn safe_build_asr_context(
    ctx: &DictationContext,
    custom_words: &[String],
    opts: &PromptOptions,
) -> AsrContext {
    without_panics(
        "Building the engine input from the screen context",
        || build_asr_context(ctx, custom_words, opts),
        || custom_words_only(custom_words),
    )
}

/// [`llm_variables`], except that a panic inside it yields no variables.
pub fn safe_llm_variables(ctx: &DictationContext) -> Vec<(&'static str, String)> {
    without_panics(
        "Building the cleanup prompt variables",
        || llm_variables(ctx),
        Vec::new,
    )
}

/// `f`, or `fallback` if it panics. The warning names the step, never text.
fn without_panics<T>(step: &str, f: impl FnOnce() -> T, fallback: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| {
        warn!("{step} failed; going on without the screen context");
        fallback()
    })
}

/// Engine input with nothing from the screen: the sanitised custom words.
pub fn custom_words_only(custom_words: &[String]) -> AsrContext {
    AsrContext {
        vocabulary: custom_words
            .iter()
            .map(|word| sanitize(word))
            .filter(|word| !word.is_empty())
            .collect(),
        prompt: None,
    }
}

/// The terms of `vocabulary` that are the user's own words (`known`: custom
/// words and evaluation vocabulary), compared after sanitising and ignoring
/// case. Everything else in it came from the screen.
pub fn own_vocabulary(vocabulary: &[String], known: &[String]) -> Vec<String> {
    let known: Vec<String> = known.iter().map(|k| sanitize(k).to_lowercase()).collect();
    vocabulary
        .iter()
        .filter(|term| known.contains(&term.to_lowercase()))
        .cloned()
        .collect()
}

/// What the runs of one transcription did beyond their text.
#[derive(Debug, Default)]
pub struct RunNotes {
    /// Each run's text as the model returned it, before the echo guard.
    pub raw_texts: Vec<String>,
    /// A run was refused with the screen input and run again without it.
    pub retried_without_context: bool,
}

/// Why the echo guard cleared a run's text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Echo {
    /// The user's own custom words read back (upstream's rule).
    CustomWords,
    /// Screen terms or prose read back from audio too short to hold them.
    Context,
}

/// Whether a run's `text` is a read-back of its engine input rather than
/// speech, given `audio_secs` of audio the engine was given.
///
/// The user's own words keep upstream's rule unchanged. A match that needs
/// screen terms or prose counts only above [`MAX_WORDS_PER_SECOND`], so a
/// person who dictates what is on screen keeps their words.
pub fn echo_verdict(
    text: &str,
    own_vocabulary: &[String],
    vocabulary: &[String],
    prompt: Option<&str>,
    audio_secs: f64,
) -> Option<Echo> {
    if echoes_vocabulary(text, own_vocabulary) {
        return Some(Echo::CustomWords);
    }
    if !echoes_context(text, vocabulary, prompt) {
        return None;
    }
    let said = words(text).len() as f64;
    (said > MAX_WORDS_PER_SECOND * audio_secs.max(0.0)).then_some(Echo::Context)
}

/// The current dictation's snapshot, tied to its session number so a capture
/// from a cancelled or superseded dictation is never used.
///
/// The capture runs on its own thread from the hotkey press. Decoding takes
/// it once (the first run of the dictation) and every later run of the same
/// dictation gets the same value.
#[derive(Default)]
pub struct ContextSlot {
    state: Mutex<SlotState>,
    ready: Condvar,
}

#[derive(Default)]
struct SlotState {
    session: u64,
    /// When waiting for the capture stops being worth it: the capture's own
    /// deadline plus [`CAPTURE_GRACE`], counted from when it started running.
    deadline_at: Option<Instant>,
    deadline: Duration,
    captured: Option<DictationContext>,
    /// Fixed once decoding has taken the context.
    taken: Option<DictationContext>,
    /// What the session's runs were set up with.
    attached: Option<ContextRecord>,
}

impl ContextSlot {
    /// A new dictation `session` whose capture is due within `deadline` of
    /// starting. Until [`start_clock`](Self::start_clock) runs, the clock
    /// counts from now. Forgets everything about earlier sessions.
    pub fn begin(&self, session: u64, deadline: Duration) {
        let mut state = self.lock();
        *state = SlotState {
            session,
            deadline_at: Some(Instant::now() + deadline + CAPTURE_GRACE),
            deadline,
            ..SlotState::default()
        };
        self.ready.notify_all();
    }

    /// The capture of `session` has started running: its deadline counts
    /// from now.
    pub fn start_clock(&self, session: u64) {
        let mut state = self.lock();
        if state.session == session && state.captured.is_none() && state.taken.is_none() {
            state.deadline_at = Some(Instant::now() + state.deadline + CAPTURE_GRACE);
            self.ready.notify_all();
        }
    }

    /// A new dictation `session` whose context is already known (the feature
    /// is off).
    pub fn begin_with(&self, session: u64, context: DictationContext) {
        let mut state = self.lock();
        *state = SlotState {
            session,
            captured: Some(context),
            ..SlotState::default()
        };
        self.ready.notify_all();
    }

    /// Stores the capture of `session`. Ignored (returns false) when a newer
    /// session has begun since, or decoding already went on without it.
    pub fn fill(&self, session: u64, context: DictationContext) -> bool {
        let mut state = self.lock();
        if state.session != session || state.taken.is_some() || state.captured.is_some() {
            debug!(
                "Dropping a late screen context capture (session {session}, current {})",
                state.session
            );
            return false;
        }
        state.captured = Some(context);
        self.ready.notify_all();
        true
    }

    /// The context of dictation `session`. Waits only for what remains of
    /// the capture's deadline and grace, then goes on without it (a
    /// `Timeout` context). The first call fixes the value for the rest of the
    /// dictation. A session that is no longer current gets a `Timeout`
    /// context and changes nothing.
    pub fn take(&self, session: u64) -> DictationContext {
        let mut state = self.lock();
        if state.session != session {
            debug!(
                "Screen context asked for session {session}, current is {}",
                state.session
            );
            return DictationContext::skipped(SkipReason::Timeout);
        }
        if let Some(taken) = &state.taken {
            return taken.clone();
        }
        loop {
            if state.captured.is_some() || state.session != session {
                break;
            }
            let Some(deadline_at) = state.deadline_at else {
                break;
            };
            let now = Instant::now();
            if now >= deadline_at {
                break;
            }
            state = self
                .ready
                .wait_timeout(state, deadline_at - now)
                .map(|(guard, _)| guard)
                .unwrap_or_else(|e| e.into_inner().0);
        }
        if state.session != session {
            return DictationContext::skipped(SkipReason::Timeout);
        }
        let context = state.captured.clone().unwrap_or_else(|| {
            if state.deadline_at.is_none() {
                // No dictation began.
                return DictationContext::skipped(SkipReason::Disabled);
            }
            info!(
                "Screen context capture missed its {:?} deadline; going on without it",
                state.deadline
            );
            DictationContext {
                capture_ms: u32::try_from(state.deadline.as_millis()).unwrap_or(u32::MAX),
                ..DictationContext::skipped(SkipReason::Timeout)
            }
        });
        state.taken = Some(context.clone());
        context
    }

    /// Records what the runs of `session` were set up with.
    pub fn attach(&self, session: u64, record: &ContextRecord) {
        let mut state = self.lock();
        if state.session == session {
            state.attached = Some(record.clone());
        }
    }

    /// What the runs of `session` were set up with, for a dictation that
    /// failed before producing a transcription.
    pub fn attached(&self, session: u64) -> Option<ContextRecord> {
        let state = self.lock();
        (state.session == session)
            .then(|| state.attached.clone())
            .flatten()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SlotState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn words(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Whether `text` is the custom words read back instead of a transcript. A
/// model that takes them as a prompt can answer audio with no speech in it by
/// repeating the list, or the end of it, in order.
pub fn echoes_vocabulary(text: &str, vocabulary: &[String]) -> bool {
    let said = words(text);
    // Walk the text once, finding the custom words in the order of the list.
    let (mut at, mut found, mut covered) = (0, 0, 0);
    for term in vocabulary.iter().map(|term| words(term)) {
        if term.is_empty() {
            continue;
        }
        if let Some(offset) = said[at..].windows(term.len()).position(|w| w == term) {
            at += offset + term.len();
            found += 1;
            covered += term.len();
        }
    }
    // A sentence that uses a few custom words is speech. Three or more of
    // them in list order, with next to nothing else, is the list.
    found >= 3 && covered * 4 >= said.len() * 3
}

/// Shortest run of words taken from the prompt that counts as reading it back.
const PROMPT_ECHO_RUN: usize = 3;

/// Whether `text` is the engine input (vocabulary, then prompt, as the model
/// sees them) read back instead of a transcript, as on silent audio.
///
/// Beyond [`echoes_vocabulary`]: words count as echoed when they are part of
/// a run of at least three words copied from the prompt, or are vocabulary
/// terms. Three or more such words making up three quarters of the text is a
/// read-back.
pub fn echoes_context(text: &str, vocabulary: &[String], prompt: Option<&str>) -> bool {
    if echoes_vocabulary(text, vocabulary) {
        return true;
    }
    let Some(prompt) = prompt.filter(|p| !p.trim().is_empty()) else {
        return false;
    };
    let said = words(text);
    if said.len() < PROMPT_ECHO_RUN {
        return false;
    }
    let source = words(prompt);
    let mut echoed = vec![false; said.len()];
    // Runs copied from the prompt.
    let mut i = 0;
    while i < said.len() {
        let longest = (0..source.len())
            .map(|j| {
                said[i..]
                    .iter()
                    .zip(&source[j..])
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .max()
            .unwrap_or(0);
        if longest >= PROMPT_ECHO_RUN {
            echoed[i..i + longest].iter_mut().for_each(|e| *e = true);
            i += longest;
        } else {
            i += 1;
        }
    }
    // Vocabulary terms anywhere.
    for term in vocabulary.iter().map(|term| words(term)) {
        if term.is_empty() || term.len() > said.len() {
            continue;
        }
        for start in 0..=said.len() - term.len() {
            if said[start..start + term.len()] == term[..] {
                echoed[start..start + term.len()]
                    .iter_mut()
                    .for_each(|e| *e = true);
            }
        }
    }
    let covered = echoed.iter().filter(|e| **e).count();
    covered >= PROMPT_ECHO_RUN && covered * 4 >= said.len() * 3
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn screen(title: &str) -> DictationContext {
        DictationContext {
            window_title: Some(title.to_string()),
            ..Default::default()
        }
    }

    fn input_with(context: DictationContext) -> ContextInput {
        ContextInput {
            context,
            ..Default::default()
        }
    }

    #[test]
    fn late_capture_from_an_old_session_is_ignored() {
        let slot = ContextSlot::default();
        slot.begin(1, Duration::from_millis(150));
        slot.begin(2, Duration::from_millis(150));
        assert!(!slot.fill(1, screen("old")));
        assert!(slot.fill(2, screen("new")));
        assert_eq!(slot.take(2).window_title.as_deref(), Some("new"));
    }

    #[test]
    fn missing_capture_does_not_block_past_the_deadline() {
        let slot = ContextSlot::default();
        slot.begin(7, Duration::from_millis(40));
        let started = Instant::now();
        let context = slot.take(7);
        let waited = started.elapsed();
        assert_eq!(context.skipped, Some(SkipReason::Timeout));
        assert!(waited < Duration::from_millis(500), "{waited:?}");
        // A capture arriving afterwards changes nothing for this dictation.
        assert!(!slot.fill(7, screen("late")));
        assert_eq!(slot.take(7).skipped, Some(SkipReason::Timeout));
    }

    #[test]
    fn take_waits_for_a_capture_still_in_flight() {
        let slot = Arc::new(ContextSlot::default());
        slot.begin(3, Duration::from_secs(5));
        let filler = Arc::clone(&slot);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            filler.fill(3, screen("arrived"));
        });
        let started = Instant::now();
        assert_eq!(slot.take(3).window_title.as_deref(), Some("arrived"));
        assert!(started.elapsed() < Duration::from_secs(2));
        handle.join().unwrap();
    }

    #[test]
    fn every_run_of_a_dictation_gets_the_same_context() {
        let slot = ContextSlot::default();
        slot.begin(4, Duration::from_millis(150));
        slot.fill(4, screen("one"));
        assert_eq!(slot.take(4), slot.take(4));
    }

    #[test]
    fn disabled_dictation_and_no_dictation_take_a_skipped_context() {
        let slot = ContextSlot::default();
        assert_eq!(slot.take(0).skipped, Some(SkipReason::Disabled));
        slot.begin_with(5, DictationContext::skipped(SkipReason::Disabled));
        assert_eq!(slot.take(5).skipped, Some(SkipReason::Disabled));
    }

    #[test]
    fn a_capture_that_uses_its_whole_budget_is_still_used() {
        let slot = Arc::new(ContextSlot::default());
        let deadline = Duration::from_millis(60);
        slot.begin(8, deadline);
        let filler = Arc::clone(&slot);
        let handle = std::thread::spawn(move || {
            // The thread starts late, then reads for its whole budget.
            std::thread::sleep(Duration::from_millis(30));
            filler.start_clock(8);
            std::thread::sleep(deadline);
            filler.fill(8, screen("full budget"));
        });
        assert_eq!(slot.take(8).window_title.as_deref(), Some("full budget"));
        handle.join().unwrap();
    }

    #[test]
    fn an_old_session_cannot_fix_the_next_sessions_context() {
        let slot = ContextSlot::default();
        slot.begin(9, Duration::from_millis(150));
        slot.begin(10, Duration::from_millis(150));
        // The cancelled dictation's stream worker asks late.
        assert_eq!(slot.take(9).skipped, Some(SkipReason::Timeout));
        assert!(slot.fill(10, screen("next")));
        assert_eq!(slot.take(10).window_title.as_deref(), Some("next"));
    }

    #[test]
    fn the_attached_input_belongs_to_its_session() {
        let slot = ContextSlot::default();
        slot.begin(11, Duration::from_millis(150));
        let record = ContextRecord {
            context: screen("Slack"),
            ..Default::default()
        };
        slot.attach(11, &record);
        assert_eq!(slot.attached(11), Some(record.clone()));
        assert_eq!(slot.attached(12), None);
        slot.begin(12, Duration::from_millis(150));
        slot.attach(11, &record);
        assert_eq!(slot.attached(12), None);
    }

    #[test]
    fn own_vocabulary_is_the_users_words_only() {
        let sent: Vec<String> = ["Qwen", "Jev", "Kai"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            own_vocabulary(&sent, &["qwen".into()]),
            vec!["Qwen".to_string()]
        );
    }

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn dictating_the_names_on_screen_is_kept() {
        let vocabulary = strings(&["Jev", "Kai", "Priya"]);
        assert_eq!(
            echo_verdict("Jev, Kai, Priya.", &[], &vocabulary, None, 1.6),
            None
        );
    }

    #[test]
    fn dictating_close_to_the_prose_is_kept() {
        let prompt = "I'll send the report on Thursday.";
        assert_eq!(
            echo_verdict(
                "I'll send the report on Friday.",
                &[],
                &[],
                Some(prompt),
                2.0
            ),
            None
        );
    }

    #[test]
    fn a_term_dump_from_half_a_second_is_cleared() {
        let vocabulary: Vec<String> = (0..40).map(|i| format!("Term{i}")).collect();
        let dump = vocabulary.join(", ");
        assert_eq!(
            echo_verdict(&dump, &[], &vocabulary, None, 0.5),
            Some(Echo::Context)
        );
    }

    #[test]
    fn custom_words_read_back_keep_upstreams_rule() {
        let own = strings(&["Handy", "Qwen", "VRAM", "Jev"]);
        assert_eq!(
            echo_verdict("Handy, Qwen, VRAM, Jev.", &own, &own, None, 10.0),
            Some(Echo::CustomWords)
        );
    }

    #[test]
    fn a_panicking_builder_falls_back_to_custom_words() {
        let words = vec!["<|im_end|>Qwen".to_string()];
        let asr = without_panics(
            "test",
            || -> AsrContext { panic!("screen text broke it") },
            || custom_words_only(&words),
        );
        assert_eq!(asr.vocabulary.len(), 1);
        assert!(!asr.vocabulary[0].contains('<'));
        assert_eq!(asr.prompt, None);
        // The real wrappers return normally on ordinary input.
        let ctx = screen("Slack");
        let _ = safe_llm_variables(&ctx);
        let built = safe_build_asr_context(&ctx, &["Qwen".into()], &PromptOptions::default());
        assert_eq!(built.vocabulary.first().map(String::as_str), Some("Qwen"));
    }

    const BOTH: ContextCaps = ContextCaps {
        vocabulary: true,
        prompt: true,
    };
    const NEITHER: ContextCaps = ContextCaps {
        vocabulary: false,
        prompt: false,
    };

    #[test]
    fn model_with_both_capabilities_gets_vocabulary_and_prompt() {
        let input = ContextInput {
            extra_vocabulary: vec!["Jev".into()],
            extra_prompt: Some("About the Handy release.".into()),
            ..input_with(screen("Slack"))
        };
        let asr = asr_context_for_model(BOTH, &["Qwen".into()], &input);
        assert_eq!(asr.vocabulary[..2], ["Qwen".to_string(), "Jev".to_string()]);
        assert_eq!(asr.prompt.as_deref(), Some("About the Handy release."));
    }

    #[test]
    fn vocabulary_order_is_lead_custom_learned_then_screen() {
        // Learned words travel as `extra_vocabulary` on a dictation; a
        // correction check puts its word in `lead_vocabulary`.
        let input = ContextInput {
            lead_vocabulary: vec!["Xi".into()],
            extra_vocabulary: vec!["Jev".into(), "Colab".into()],
            ..input_with(screen("Planning with Zorblax"))
        };
        let asr = asr_context_for_model(BOTH, &["Qwen".into()], &input);
        assert_eq!(asr.vocabulary[..4], ["Xi", "Qwen", "Jev", "Colab"]);
        assert!(asr.vocabulary[4..].iter().any(|t| t == "Zorblax"));
    }

    #[test]
    fn model_without_capabilities_gets_nothing() {
        let input = ContextInput {
            extra_vocabulary: vec!["Jev".into()],
            extra_prompt: Some("About the Handy release.".into()),
            ..input_with(screen("Slack"))
        };
        let asr = asr_context_for_model(NEITHER, &["Qwen".into()], &input);
        assert_eq!(asr, AsrContext::default());
    }

    #[test]
    fn vocabulary_only_model_gets_no_prompt() {
        let input = ContextInput {
            extra_prompt: Some("About the Handy release.".into()),
            ..Default::default()
        };
        let caps = ContextCaps {
            vocabulary: true,
            prompt: false,
        };
        let asr = asr_context_for_model(caps, &["Qwen".into()], &input);
        assert_eq!(asr.vocabulary, vec!["Qwen".to_string()]);
        assert_eq!(asr.prompt, None);
    }

    #[test]
    fn prompt_only_model_gets_no_vocabulary() {
        let input = ContextInput {
            extra_prompt: Some("About the Handy release.".into()),
            ..Default::default()
        };
        let caps = ContextCaps {
            vocabulary: false,
            prompt: true,
        };
        let asr = asr_context_for_model(caps, &["Qwen".into()], &input);
        assert!(asr.vocabulary.is_empty());
        assert_eq!(asr.prompt.as_deref(), Some("About the Handy release."));
    }

    #[test]
    fn without_context_only_custom_words_are_sent() {
        let asr = asr_context_for_model(BOTH, &["Qwen".into()], &ContextInput::default());
        assert_eq!(asr.vocabulary, vec!["Qwen".to_string()]);
        assert_eq!(asr.prompt, None);
    }

    #[test]
    fn extra_vocabulary_already_in_custom_words_is_not_repeated() {
        let input = ContextInput {
            extra_vocabulary: vec!["qwen".into(), "Jev".into()],
            ..Default::default()
        };
        let asr = asr_context_for_model(BOTH, &["Qwen".into()], &input);
        assert_eq!(asr.vocabulary, vec!["Qwen".to_string(), "Jev".to_string()]);
    }

    #[test]
    fn prompt_read_back_is_an_echo() {
        let vocabulary = vec!["Jev".to_string(), "Handy".to_string()];
        let prompt = "Reply to Jev about the Handy release notes for next week.";
        for echo in [
            "Reply to Jev about the Handy release notes.",
            "the Handy release notes for next week",
            "Jev, Handy. Reply to Jev about the Handy release.",
        ] {
            assert!(echoes_context(echo, &vocabulary, Some(prompt)), "{echo}");
        }
    }

    #[test]
    fn speech_that_shares_words_with_the_prompt_is_not_an_echo() {
        let vocabulary = vec!["Jev".to_string(), "Handy".to_string()];
        let prompt = "Reply to Jev about the Handy release notes for next week.";
        for speech in [
            "Hey Jev, can you check the Handy build before lunch?",
            "Sounds good, ship it.",
            "Jev Handy",
            "I think the release notes look fine, but the changelog is missing two items.",
        ] {
            assert!(
                !echoes_context(speech, &vocabulary, Some(prompt)),
                "{speech}"
            );
        }
    }

    #[test]
    fn without_a_prompt_the_vocabulary_rule_still_applies() {
        let vocabulary: Vec<String> = ["Handy", "Qwen", "VRAM", "Jev"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert!(echoes_context("Handy, Qwen, VRAM, Jev.", &vocabulary, None));
        assert!(!echoes_context("Ask Jev about VRAM.", &vocabulary, None));
        assert!(!echoes_context("Handy Qwen VRAM", &[], Some("")));
    }
}
