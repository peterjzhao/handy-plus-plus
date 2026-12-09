//! Every edit a watch sees, kept as a training pair against the
//! dictation's history row, whether or not a word is learned from it. Pure:
//! which version counts as an edit, and the word that says what the learner
//! made of it. The row itself is written by the history manager.

use super::edit::words;

/// What the learner made of a saved edit, stored as `observed_verdict`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservedVerdict {
    /// A word was learned from it.
    Learned,
    /// A rare word, learned if the same fix is seen again.
    Candidate,
    /// An everyday word the recording confirmed, kept as a pair.
    Pair,
    /// It changed a replacement back, which ended that replacement.
    Undone,
    /// A fix of a word the user had taken back; never learned again.
    Rejected,
    /// A swap that needed the recording check, and the check could not run.
    Unchecked,
    /// No swap the learner keeps: a rewording, punctuation or spacing, or a
    /// swap the recording did not confirm.
    NotAFix,
    /// Saved before the learner is done with it.
    Pending,
    /// The saved text is a rewrite, not the version judged: the learner's
    /// outcome is not about it.
    Rewritten,
}

impl ObservedVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Learned => "learned",
            Self::Candidate => "candidate",
            Self::Pair => "pair",
            Self::Undone => "undone",
            Self::Rejected => "rejected",
            Self::Unchecked => "unchecked",
            Self::NotAFix => "not_a_fix",
            Self::Pending => "pending",
            Self::Rewritten => "rewritten",
        }
    }
}

/// Whether a whole-field paste retyped as `text` is likely still this
/// dictation and not the next message in a chat box: between half and
/// double the paste's words, and at least one.
pub fn retype_fits(pasted: &str, text: &str) -> bool {
    let (before, after) = (words(pasted).len(), words(text).len());
    after >= 1 && after * 2 >= before && after <= before * 2
}

/// The edit to save from the version of the span a watch ended on, or
/// `None` when there is nothing to save: no change, an empty span (a chat
/// box that empties on send looks the same as deleting), or plain continued
/// typing (the pasted text untouched, with text only added before or after
/// it). Spaces and line breaks at either end are not the user's edit (the
/// paste adds a trailing space; a span at a field's edge takes in what lies
/// there) and are trimmed; inside, any change counts, capitals and spacing
/// included.
pub fn observed_edit(pasted: &str, span: &str) -> Option<String> {
    let pasted = pasted.trim();
    let span = span.trim();
    if span.is_empty() || span == pasted || continued_typing(pasted, span) {
        return None;
    }
    Some(span.to_string())
}

/// Whether `span` is `pasted` with text added before or after it only. An
/// addition that runs on into a pasted word ("Jeff" typed on to "Jeffrey")
/// is an edit of that word, not continued typing.
fn continued_typing(pasted: &str, span: &str) -> bool {
    if pasted.is_empty() {
        return false;
    }
    let word_char = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
    span.match_indices(pasted).any(|(at, _)| {
        let before = &span[..at];
        let after = &span[at + pasted.len()..];
        let joins_before =
            word_char(before.chars().next_back()) && word_char(pasted.chars().next());
        let joins_after = word_char(pasted.chars().next_back()) && word_char(after.chars().next());
        !joins_before && !joins_after
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PASTED: &str = "Y Z and R";

    #[test]
    fn a_total_rewrite_of_a_short_dictation_is_saved() {
        assert_eq!(
            observed_edit(PASTED, "why is there an R").as_deref(),
            Some("why is there an R")
        );
    }

    #[test]
    fn no_change_is_not_saved() {
        assert_eq!(observed_edit(PASTED, PASTED), None);
    }

    #[test]
    fn an_empty_span_is_not_saved() {
        assert_eq!(observed_edit(PASTED, ""), None);
        assert_eq!(observed_edit(PASTED, " \n "), None);
    }

    #[test]
    fn continued_typing_is_not_saved() {
        assert_eq!(observed_edit(PASTED, "Y Z and R and then more"), None);
        assert_eq!(observed_edit(PASTED, "So: Y Z and R"), None);
        assert_eq!(observed_edit(PASTED, "Oh. Y Z and R.\nNext line"), None);
        // Run on into a pasted word: an edit of that word.
        assert_eq!(
            observed_edit("ask Jeff", "ask Jeffrey").as_deref(),
            Some("ask Jeffrey")
        );
        assert_eq!(
            observed_edit("ask Jeff", "task Jeff").as_deref(),
            Some("task Jeff")
        );
        // Added to and edited inside: saved.
        assert_eq!(
            observed_edit(PASTED, "Y Z or R, then more").as_deref(),
            Some("Y Z or R, then more")
        );
    }

    #[test]
    fn a_space_the_paste_added_does_not_count() {
        assert_eq!(observed_edit(PASTED, "Y Z and R "), None);
        assert_eq!(observed_edit(PASTED, "Y Z and R\n"), None);
        assert_eq!(observed_edit("Y Z and R ", PASTED), None);
        // A space at the start of a field the span begins at.
        assert_eq!(observed_edit(PASTED, " Y Z and R"), None);
    }

    #[test]
    fn spacing_and_capitals_inside_are_saved() {
        assert_eq!(
            observed_edit(PASTED, "Y Z  and R").as_deref(),
            Some("Y Z  and R")
        );
        assert_eq!(
            observed_edit(PASTED, "y z and r").as_deref(),
            Some("y z and r")
        );
        assert_eq!(
            observed_edit(PASTED, "Y Z and R ok").as_deref(),
            None,
            "a word added after is continued typing"
        );
    }

    #[test]
    fn a_retype_fits_between_half_and_double_the_words() {
        assert!(retype_fits("Y Z and R", "why is there an R"));
        assert!(retype_fits("one two three four", "one two"));
        assert!(!retype_fits("one two three four", "one"));
        assert!(retype_fits("one two", "a b c d"));
        assert!(!retype_fits("one two", "a b c d e"));
        assert!(!retype_fits("one", "..."));
    }

    #[test]
    fn verdict_words_are_fixed() {
        use ObservedVerdict::*;
        let words: Vec<&str> = [
            Learned, Candidate, Pair, Undone, Rejected, Unchecked, NotAFix, Pending, Rewritten,
        ]
        .iter()
        .map(|v| v.as_str())
        .collect();
        assert_eq!(
            words,
            [
                "learned",
                "candidate",
                "pair",
                "undone",
                "rejected",
                "unchecked",
                "not_a_fix",
                "pending",
                "rewritten"
            ]
        );
    }
}
