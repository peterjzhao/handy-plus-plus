//! On-screen context for dictation (Handy++).
//!
//! - `types`: the shared contract.
//! - `collector`: reads the screen through the platform accessibility API.
//! - `terms`: picks the rare, spelling-sensitive words out of a context.
//! - `prompt`: turns a context into engine input and LLM template variables.

pub mod collector;
pub mod prompt;
pub mod terms;
pub mod types;

pub use types::{AsrContext, CaptureOptions, DictationContext, PromptOptions, SkipReason};
