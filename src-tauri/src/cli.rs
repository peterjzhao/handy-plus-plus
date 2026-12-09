use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug, Clone, Default)]
#[command(name = "handy", about = "Handy - Speech to Text")]
pub struct CliArgs {
    /// Start with the main window hidden
    #[arg(long)]
    pub start_hidden: bool,

    /// Disable the system tray icon
    #[arg(long)]
    pub no_tray: bool,

    /// Toggle transcription on/off (sent to the running instance, or starts
    /// recording once Handy has launched)
    #[arg(long)]
    pub toggle_transcription: bool,

    /// Toggle transcription with post-processing on/off (sent to the running
    /// instance, or starts recording once Handy has launched)
    #[arg(long)]
    pub toggle_post_process: bool,

    /// Cancel the current operation (sent to the running instance; does
    /// nothing if Handy isn't running yet)
    #[arg(long)]
    pub cancel: bool,

    /// Enable debug mode with verbose logging
    #[arg(long)]
    pub debug: bool,

    /// Transcribe this WAV (16 kHz mono) headlessly and exit. Runs the same
    /// batch transcription path as the app — no mic, no silence removal, no
    /// download (the model must already be installed). Long audio is still
    /// chunked at pauses, as in the app.
    #[arg(short = 'f', long, value_name = "WAV")]
    pub transcribe_file: Option<PathBuf>,

    /// Model id to load for --transcribe-file (default: the selected model).
    #[arg(long)]
    pub model: Option<String>,

    /// Hard-select the compute device for --transcribe-file by its registry
    /// index (see --list-devices). Omit to use the persisted accelerator
    /// setting. transcribe-cpp (whisper-family) models only.
    #[arg(long, value_name = "N")]
    pub device_index: Option<usize>,

    /// List the transcribe-cpp compute devices (with indices) and exit.
    #[arg(long)]
    pub list_devices: bool,

    /// List the available models (with ids) and exit. Pass an id to --model.
    /// Honors --json for machine-readable output.
    #[arg(long)]
    pub list_models: bool,

    /// Repeat the transcription N times (best_ms reports the fastest run).
    #[arg(long, value_name = "N")]
    pub repeat: Option<usize>,

    /// Emit --transcribe-file results as JSON.
    #[arg(long)]
    pub json: bool,

    /// For --transcribe-file: run the file through a dictation's speech gate
    /// and quiet-recording gain first (Silero plus energy, offline policy),
    /// as if it had been recorded with the key held. Exits 3 when the gate
    /// finds no speech.
    #[arg(long, requires = "transcribe_file")]
    pub gate: bool,

    /// For --transcribe-file: extra vocabulary, one term per line, sent after
    /// the custom words (models with vocabulary support only).
    #[arg(long, value_name = "PATH", requires = "transcribe_file")]
    pub vocabulary_file: Option<PathBuf>,

    /// For --transcribe-file: free-text context for the model's prompt
    /// (models with context-prompt support only).
    #[arg(long, value_name = "PATH", requires = "transcribe_file")]
    pub prompt_file: Option<PathBuf>,

    /// For --transcribe-file: an on-screen context (DictationContext JSON),
    /// turned into engine input exactly as a dictation's is.
    #[arg(long, value_name = "PATH", requires = "transcribe_file")]
    pub context_json: Option<PathBuf>,

    /// For --transcribe-file: also send the text before the caret from
    /// --context-json as free-text context.
    #[arg(long, requires = "transcribe_file")]
    pub context_prose: bool,

    /// Write the dictations reviewed in History, with their recordings, to
    /// this directory as a test set (manifest.jsonl and wav/), then exit.
    /// Reads the database read-only, so Handy can keep running.
    #[arg(long, value_name = "DIR")]
    pub export_testset: Option<PathBuf>,

    /// For --export-testset: every entry with a recording, reviewed or not.
    #[arg(long, requires = "export_testset")]
    pub all: bool,

    /// For --export-testset: write into a directory that isn't empty.
    #[arg(long, requires = "export_testset")]
    pub force: bool,

    /// For --export-testset: also every unreviewed entry with an edit the
    /// correction watch saved.
    #[arg(long, requires = "export_testset")]
    pub observed: bool,
}

impl CliArgs {
    /// Whether any flag asks for engine input beyond the settings.
    pub fn has_context_flags(&self) -> bool {
        self.vocabulary_file.is_some()
            || self.prompt_file.is_some()
            || self.context_json.is_some()
            || self.context_prose
    }
}

/// Terms from a vocabulary file: one per line, blank lines skipped, each
/// made safe for the engine.
pub fn parse_vocabulary(text: &str) -> Vec<String> {
    text.lines()
        .map(crate::context::prompt::sanitize)
        .map(|term| term.trim().to_string())
        .filter(|term| !term.is_empty())
        .collect()
}

/// A prompt file's text made safe for the engine; `None` when blank.
pub fn parse_prompt(text: &str) -> Option<String> {
    let prompt = crate::context::prompt::sanitize(text).trim().to_string();
    (!prompt.is_empty()).then_some(prompt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_evaluation_flags() {
        let args = CliArgs::try_parse_from([
            "handy",
            "--transcribe-file",
            "a.wav",
            "--vocabulary-file",
            "v.txt",
            "--prompt-file",
            "p.txt",
            "--context-json",
            "c.json",
            "--context-prose",
            "--json",
        ])
        .expect("parses");
        assert_eq!(args.vocabulary_file, Some(PathBuf::from("v.txt")));
        assert_eq!(args.prompt_file, Some(PathBuf::from("p.txt")));
        assert_eq!(args.context_json, Some(PathBuf::from("c.json")));
        assert!(args.context_prose && args.json && args.has_context_flags());
    }

    #[test]
    fn evaluation_flags_need_a_file_to_transcribe() {
        assert!(CliArgs::try_parse_from(["handy", "--vocabulary-file", "v.txt"]).is_err());
        assert!(CliArgs::try_parse_from(["handy", "--context-prose"]).is_err());
        let plain = CliArgs::try_parse_from(["handy", "--transcribe-file", "a.wav"]).unwrap();
        assert!(!plain.has_context_flags());
    }

    #[test]
    fn parses_the_export_flags() {
        let args =
            CliArgs::try_parse_from(["handy", "--export-testset", "out", "--all", "--force"])
                .expect("parses");
        assert_eq!(args.export_testset, Some(PathBuf::from("out")));
        assert!(args.all && args.force && !args.observed);
        let args = CliArgs::try_parse_from(["handy", "--export-testset", "out", "--observed"])
            .expect("parses");
        assert!(args.observed && !args.all);
        assert!(CliArgs::try_parse_from(["handy", "--observed"]).is_err());
        assert!(CliArgs::try_parse_from(["handy", "--all"]).is_err());
        assert!(CliArgs::try_parse_from(["handy", "--force"]).is_err());
    }

    #[test]
    fn vocabulary_file_is_one_term_per_line() {
        assert_eq!(
            parse_vocabulary("Jev\n\n  Qwen3-ASR  \r\nHandy++\n"),
            vec!["Jev", "Qwen3-ASR", "Handy++"]
        );
        assert_eq!(parse_prompt("  \n "), None);
        assert_eq!(parse_prompt(" About Jev. ").as_deref(), Some("About Jev."));
    }
}
