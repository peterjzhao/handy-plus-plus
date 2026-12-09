//! Shared contract for on-screen dictation context (Handy++).
//!
//! One snapshot is taken when the dictation hotkey is pressed and travels with
//! that dictation: into the speech model's prompt, into the LLM cleanup prompt
//! and into history. Nothing is read at any other time.
//!
//! This file is the interface between the collector, the term extractor and
//! the transcription pipeline. Change it only together with all three.

use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Why a capture carries no text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipReason {
    /// The feature is switched off in settings.
    Disabled,
    /// Accessibility permission is not granted.
    NoPermission,
    /// Secure event input is on (a password prompt is active somewhere).
    SecureInput,
    /// The focused element is a secure or protected field.
    SecureField,
    /// The frontmost app is on the exclusion list (password managers, user list).
    ExcludedApp,
    /// The frontmost app is Handy++ itself.
    OwnApp,
    /// No focused application or element could be found.
    NoFocus,
    /// The deadline passed before anything useful was read.
    Timeout,
    /// This platform has no collector.
    Unsupported,
}

/// What was on screen when a dictation started.
///
/// Every text field is plain text exactly as read, not yet sanitised for any
/// prompt. Empty string means "not available". All fields are bounded by the
/// collector (see `CaptureOptions`), so the whole struct stays small enough to
/// store per dictation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DictationContext {
    /// Localised name of the frontmost app, e.g. "Cursor".
    pub app_name: Option<String>,
    /// Bundle identifier of the frontmost app.
    pub bundle_id: Option<String>,
    /// Title of the focused window.
    pub window_title: Option<String>,
    /// File names (basename only, no directories) of the focused document(s),
    /// most relevant first.
    pub documents: Vec<String>,
    /// URL of the focused web page, if the focus is inside web content.
    pub url: Option<String>,
    /// Text in the focused field before the caret or selection, nearest text last.
    pub text_before: String,
    /// The current selection in the focused field.
    pub selected_text: String,
    /// Text in the focused field after the caret or selection.
    pub text_after: String,
    /// Other text visible in the focused window, in reading order.
    pub visible_text: String,
    /// Set when the text fields were deliberately left empty.
    pub skipped: Option<SkipReason>,
    /// Wall-clock time the capture took, in milliseconds.
    pub capture_ms: u32,
}

impl DictationContext {
    /// A context that carries nothing, with the reason recorded.
    pub fn skipped(reason: SkipReason) -> Self {
        Self {
            skipped: Some(reason),
            ..Self::default()
        }
    }

    /// True when there is no text to draw terms or prose from.
    pub fn is_empty(&self) -> bool {
        self.window_title.is_none()
            && self.documents.is_empty()
            && self.url.is_none()
            && self.text_before.is_empty()
            && self.selected_text.is_empty()
            && self.text_after.is_empty()
            && self.visible_text.is_empty()
    }
}

/// Limits for one capture.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureOptions {
    /// Hard wall-clock cap for the whole capture. Whatever was read by then is
    /// returned.
    pub deadline: Duration,
    /// `None` reads the frontmost app. `Some(pid)` reads that app instead,
    /// without bringing it forward (tests and command-line tools).
    pub target_pid: Option<i32>,
    /// Bundle identifiers never to read, in addition to the built-in list.
    pub excluded_bundle_ids: Vec<String>,
    /// Walk the focused window for other visible text.
    pub read_visible_text: bool,
}

impl Default for CaptureOptions {
    fn default() -> Self {
        Self {
            deadline: Duration::from_millis(150),
            target_pid: None,
            excluded_bundle_ids: Vec::new(),
            read_visible_text: true,
        }
    }
}

/// How a context is turned into engine input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptOptions {
    /// Most terms to send from the screen, not counting the user's own custom words.
    pub max_terms: usize,
    /// Also send a tail of the text before the caret as free-text context.
    pub include_prose: bool,
    /// Longest prose tail, in characters.
    pub max_prose_chars: usize,
}

impl Default for PromptOptions {
    fn default() -> Self {
        Self {
            max_terms: 40,
            include_prose: false,
            max_prose_chars: 400,
        }
    }
}

/// What the speech engine receives for one dictation. Maps onto
/// `RunOptions.vocabulary` and `RunOptions.prompt` of transcribe-cpp. Both are
/// already sanitised.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrContext {
    /// The user's custom words first, then screen terms, best first. The engine
    /// drops terms from the end when over budget.
    pub vocabulary: Vec<String>,
    /// Free-text context, or `None`.
    pub prompt: Option<String>,
}
