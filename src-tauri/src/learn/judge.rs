//! From an edit to what is learned: the four tests together, the outcome of
//! each replacement, how a stored pair moves between states, and the order
//! learned words go to the engine. Pure.

use super::edit::{
    recording_agrees, shape, sounds_alike, words, worth_learning, Replacement, Shape,
};
use super::replace::{may_replace, Match, Rule};

/// Most learned words sent with one dictation.
pub const MAX_LEARNED_PER_DICTATION: usize = 20;

/// Test 3's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordingCheck {
    Agrees,
    Disagrees,
    /// No recording, no model, or a dictation got in the way.
    NotChecked,
}

/// Transcribes the dictation's recording again with `first` placed first in
/// the vocabulary, the way the dictation ran. `None`: not checked.
pub trait Retranscribe {
    fn transcribe_with_first(&mut self, first: &[String]) -> Option<String>;
}

/// What to do with one replacement that passed the shape test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// A rare word the recording confirmed (or, unchecked, that sounds
    /// like what was heard).
    Learn,
    /// A rare word not confirmed: learned when the same pair is seen again.
    Candidate,
    /// An everyday word the recording confirmed; kept as a pair only.
    PairOnly,
    /// An everyday word not confirmed: a change of mind. Nothing is stored.
    Drop,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub replacement: Replacement,
    pub verdict: Verdict,
    pub check: RecordingCheck,
    /// A learned word this edit took back (it was replaced, the other way,
    /// and the recording agreed).
    pub unlearn: Option<String>,
    /// Whether this fix may become a replacement once made twice, and how
    /// it would match.
    pub replaceable: Option<Match>,
    /// A replacement this dictation made that the edit changed back: it is
    /// taken back for good, and nothing else is stored for the edit.
    pub undoes: Option<Rule>,
}

/// The outcome of a replacement. A name or rare word (`rare`) is learned
/// now if the recording agrees or the spelling-based sound match passes
/// (`sounds_alike`; a change of capitals only always "sounds alike", so it
/// needs the recording), and is otherwise a candidate. An everyday word the
/// recording confirmed is kept as a pair; anything else is dropped.
pub fn verdict(
    rare: bool,
    check: RecordingCheck,
    sounds_alike: bool,
    capitals_only: bool,
) -> Verdict {
    let heard_right = check == RecordingCheck::Agrees || (sounds_alike && !capitals_only);
    match (rare, check) {
        (true, _) if heard_right => Verdict::Learn,
        (true, _) => Verdict::Candidate,
        (false, RecordingCheck::Agrees) => Verdict::PairOnly,
        (false, _) => Verdict::Drop,
    }
}

/// The recording check for one edit: one decode of the recording with all
/// the edit's new words offered first (`recording`), then the decision on
/// its text for each swap ([`recording_agrees`]), kept apart so the
/// decision can be tightened alone.
pub fn check_recording(
    replacements: &[Replacement],
    recording: &mut dyn Retranscribe,
) -> Vec<RecordingCheck> {
    if replacements.is_empty() {
        return Vec::new();
    }
    let offered: Vec<String> = replacements.iter().map(Replacement::said_phrase).collect();
    let text = recording.transcribe_with_first(&offered);
    replacements
        .iter()
        .map(|r| match &text {
            Some(text) if recording_agrees(r, text) => RecordingCheck::Agrees,
            Some(_) => RecordingCheck::Disagrees,
            None => RecordingCheck::NotChecked,
        })
        .collect()
}

/// Where `r` edits the output of a replacement fired in this dictation:
/// the rule, and what the recogniser had written in that place (the rule's
/// old side put back into the heard words).
fn edited_output(r: &Replacement, fired: &[Rule]) -> Option<(Rule, Replacement)> {
    fired.iter().find_map(|rule| {
        let to: Vec<String> = words(&rule.to).into_iter().map(|w| w.key).collect();
        let n = to.len();
        if n == 0 || n > r.heard.len() {
            return None;
        }
        let at = (0..=r.heard.len() - n).find(|&i| {
            r.heard[i..i + n]
                .iter()
                .zip(&to)
                .all(|(a, b)| super::store::same_word(a, b))
        })?;
        let mut original = r.clone();
        original
            .heard
            .splice(at..at + n, words(&rule.from).into_iter().map(|w| w.key));
        Some((rule.clone(), original))
    })
}

/// Judges the edit of `pasted` into `now`. `learned` is the current learned
/// list; `fired`, the replacements made in this dictation.
///
/// Any edit of a replacement's output takes that replacement back for good
/// and never un-learns its word. Changed to a third word, it is judged as a
/// fix of what the recogniser originally wrote ("Jeff" written as "Jev",
/// then typed as "Geoff", is judged as "Jeff" to "Geoff"). Every other swap
/// goes to the recording check, in one decode.
pub fn judge(
    pasted: &str,
    now: &str,
    learned: &[String],
    fired: &[Rule],
    recording: &mut dyn Retranscribe,
) -> Vec<Decision> {
    let Shape::Edits(replacements) = shape(pasted, now) else {
        return Vec::new();
    };
    let mut decisions = Vec::new();
    // Swaps to judge, and whether each may un-learn a word.
    let mut to_judge: Vec<(Replacement, bool)> = Vec::new();
    for r in replacements {
        match edited_output(&r, fired) {
            Some((rule, original)) => {
                decisions.push(Decision {
                    verdict: Verdict::Drop,
                    check: RecordingCheck::NotChecked,
                    unlearn: None,
                    replaceable: None,
                    undoes: Some(rule),
                    replacement: r,
                });
                let back =
                    original.heard_phrase().to_lowercase() == original.said_phrase().to_lowercase();
                if !back {
                    to_judge.push((original, false));
                }
            }
            None => to_judge.push((r, true)),
        }
    }
    let swaps: Vec<Replacement> = to_judge.iter().map(|(r, _)| r.clone()).collect();
    let checks = check_recording(&swaps, recording);
    for ((replacement, may_unlearn), check) in to_judge.into_iter().zip(checks) {
        let rare = worth_learning(&replacement, now);
        let heard = replacement.heard_phrase();
        let unlearn = learned
            .iter()
            .find(|w| super::store::same_word(w, &heard))
            .filter(|_| may_unlearn && check == RecordingCheck::Agrees)
            .cloned();
        decisions.push(Decision {
            verdict: verdict(
                rare,
                check,
                sounds_alike(&replacement),
                replacement.capitals_only(),
            ),
            check,
            unlearn,
            replaceable: may_replace(&replacement, pasted, rare),
            undoes: None,
            replacement,
        });
    }
    decisions
}

/// Where a stored pair stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Learned,
    Candidate,
    /// An everyday word, kept as a pair only.
    Pair,
    /// Learned, then taken back by a later correction or removed in
    /// Settings; never learned again on its own.
    Rejected,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Learned => "learned",
            Status::Candidate => "candidate",
            Status::Pair => "pair",
            Status::Rejected => "rejected",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "learned" => Status::Learned,
            "candidate" => Status::Candidate,
            "pair" => Status::Pair,
            "rejected" => Status::Rejected,
            _ => return None,
        })
    }
}

/// The pair's status after one more sighting with `verdict`, from its
/// stored status (`None`: first sighting). `None` for a verdict that stores
/// nothing new.
pub fn next_status(stored: Option<Status>, verdict: Verdict) -> Option<Status> {
    Some(match (stored, verdict) {
        (Some(Status::Rejected), _) => Status::Rejected,
        (Some(Status::Learned), _) => Status::Learned,
        (_, Verdict::Learn) => Status::Learned,
        (Some(Status::Candidate), Verdict::Candidate) => Status::Learned,
        (Some(Status::Candidate), _) => Status::Candidate,
        (_, Verdict::Candidate) => Status::Candidate,
        (_, Verdict::PairOnly) => Status::Pair,
        (Some(Status::Pair), Verdict::Drop) => Status::Pair,
        (None, Verdict::Drop) => return None,
    })
}

/// The learned words for one dictation, from words already sorted most
/// recent first: duplicates (ignoring case) and custom words left out, at
/// most [`MAX_LEARNED_PER_DICTATION`].
pub fn learned_vocabulary(recent_first: &[String], custom_words: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for word in recent_first {
        let word = word.trim();
        if word.is_empty()
            || out.iter().any(|w| super::store::same_word(w, word))
            || custom_words
                .iter()
                .any(|c| super::store::same_word(c.trim(), word))
        {
            continue;
        }
        out.push(word.to_string());
        if out.len() == MAX_LEARNED_PER_DICTATION {
            break;
        }
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A recording that, transcribed with a word first, says `answer`.
    pub(crate) struct FakeRecording {
        pub answer: Option<String>,
        pub calls: Vec<String>,
    }

    impl FakeRecording {
        pub fn says(text: &str) -> Self {
            Self {
                answer: Some(text.to_string()),
                calls: Vec::new(),
            }
        }
        pub fn not_kept() -> Self {
            Self {
                answer: None,
                calls: Vec::new(),
            }
        }
    }

    impl Retranscribe for FakeRecording {
        fn transcribe_with_first(&mut self, first: &[String]) -> Option<String> {
            self.calls.push(first.join("|"));
            self.answer.clone()
        }
    }

    const PASTED: &str = "Can you ask Jeff about it?";
    const FIXED: &str = "Can you ask Jev about it?";

    fn verdict_of(pasted: &str, now: &str, rec: &mut FakeRecording) -> Verdict {
        let d = judge(pasted, now, &[], &[], rec);
        assert_eq!(d.len(), 1, "{d:?}");
        d[0].verdict
    }

    #[test]
    fn retranscription_passes_fails_or_is_not_checked() {
        let mut agrees = FakeRecording::says("Can you ask Jev about it?");
        assert_eq!(verdict_of(PASTED, FIXED, &mut agrees), Verdict::Learn);
        assert_eq!(agrees.calls, ["Jev"]);

        // The model cannot hear the difference: Jev still sounds like Jeff
        // by spelling, so it is learned at once.
        let mut disagrees = FakeRecording::says("Can you ask Jeff about it?");
        assert_eq!(verdict_of(PASTED, FIXED, &mut disagrees), Verdict::Learn);
        // A rare word with neither: a candidate.
        let mut disagrees = FakeRecording::says("I think she said it was fine");
        assert_eq!(
            verdict_of(
                "I think she said it was fine",
                "I think Xi said it was fine",
                &mut disagrees
            ),
            Verdict::Candidate
        );

        // Not checked: Jev sounds like Jeff by spelling, so learned now.
        let mut missing = FakeRecording::not_kept();
        assert_eq!(verdict_of(PASTED, FIXED, &mut missing), Verdict::Learn);
    }

    #[test]
    fn same_sound_different_spelling_reaches_the_recording() {
        let pasted = "I think she said it was fine";
        let now = "I think Xi said it was fine";
        let mut agrees = FakeRecording::says("I think Xi said it was fine.");
        assert_eq!(verdict_of(pasted, now, &mut agrees), Verdict::Learn);
        assert_eq!(agrees.calls, ["Xi"]);
        // Unchecked, the spelling match fails: a candidate only.
        let mut missing = FakeRecording::not_kept();
        assert_eq!(verdict_of(pasted, now, &mut missing), Verdict::Candidate);
    }

    #[test]
    fn everyday_words_are_pairs_or_dropped() {
        let mut agrees = FakeRecording::says("put it there please");
        assert_eq!(
            verdict_of("put it their please", "put it there please", &mut agrees),
            Verdict::PairOnly
        );
        let mut disagrees = FakeRecording::says("a big house there");
        assert_eq!(
            verdict_of("a big house there", "a large house there", &mut disagrees),
            Verdict::Drop
        );
        let mut missing = FakeRecording::not_kept();
        assert_eq!(
            verdict_of(
                "see you tomorrow at noon",
                "see you Friday at noon",
                &mut missing
            ),
            Verdict::Drop,
            "a weekday is an everyday word to the term picker"
        );
        assert_eq!(
            verdict_of("a big house there", "a large house there", &mut missing),
            Verdict::Drop
        );
    }

    #[test]
    fn text_without_spaces_does_not_crash() {
        let mut rec = FakeRecording::says("我们明天去北京吧");
        let d = judge("我们明天去北经吧", "我们明天去北京吧", &[], &[], &mut rec);
        assert_eq!(d.len(), 1);
        assert_eq!(rec.calls, ["京"]);
        let _ = judge("我们明天去北经吧", "", &[], &[], &mut rec);
        let _ = judge("", "我们", &[], &[], &mut rec);
    }

    #[test]
    fn a_learned_word_replaced_back_is_unlearned_when_the_recording_agrees() {
        let learned = vec!["Jev".to_string()];
        let mut agrees = FakeRecording::says("Can you ask Jeff about it?");
        let d = judge(FIXED, PASTED, &learned, &[], &mut agrees);
        assert_eq!(d[0].unlearn.as_deref(), Some("Jev"));

        let mut disagrees = FakeRecording::says("Can you ask Jev about it?");
        assert_eq!(
            judge(FIXED, PASTED, &learned, &[], &mut disagrees)[0].unlearn,
            None
        );
    }

    #[test]
    fn one_decode_per_edit_offers_all_new_words() {
        let mut rec = FakeRecording::says("Send the Colab notebook to Jev today");
        let d = judge(
            "Send the collab notebook to Jeff today",
            "Send the Colab notebook to Jev today",
            &[],
            &[],
            &mut rec,
        );
        assert_eq!(d.len(), 2);
        assert_eq!(rec.calls, ["Colab|Jev"]);
        assert!(d.iter().all(|d| d.check == RecordingCheck::Agrees));
    }

    #[test]
    fn changing_a_replacement_back_undoes_it_without_a_check() {
        let fired = [Rule {
            from: "Jeff".into(),
            to: "Jev".into(),
            matching: Match::AnyCase,
        }];
        let mut rec = FakeRecording::says("Can you ask Jeff about it?");
        let d = judge(FIXED, PASTED, &["Jev".to_string()], &fired, &mut rec);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].undoes, Some(fired[0].clone()));
        assert_eq!(d[0].unlearn, None);
        assert!(rec.calls.is_empty());
    }

    #[test]
    fn an_edit_of_a_replacement_to_a_third_word_is_a_fix_of_the_original() {
        let fired = [Rule {
            from: "Jeff".into(),
            to: "Jev".into(),
            matching: Match::AnyCase,
        }];
        let mut rec = FakeRecording::says("Can you ask Geoff about it?");
        let d = judge(
            FIXED,
            "Can you ask Geoff about it?",
            &["Jev".to_string()],
            &fired,
            &mut rec,
        );
        assert_eq!(d.len(), 2);
        assert_eq!(d[0].undoes, Some(fired[0].clone()));
        assert_eq!(d[1].undoes, None);
        assert_eq!(d[1].unlearn, None, "Jev is never un-learned");
        assert_eq!(d[1].replacement.heard_phrase(), "Jeff");
        assert_eq!(d[1].replacement.said_phrase(), "Geoff");
        assert_eq!(rec.calls, ["Geoff"]);
    }

    #[test]
    fn statuses_move_as_specified() {
        use Status::*;
        assert_eq!(next_status(None, Verdict::Learn), Some(Learned));
        assert_eq!(next_status(None, Verdict::Candidate), Some(Candidate));
        assert_eq!(
            next_status(Some(Candidate), Verdict::Candidate),
            Some(Learned)
        );
        assert_eq!(next_status(None, Verdict::PairOnly), Some(Pair));
        assert_eq!(next_status(None, Verdict::Drop), None);
        assert_eq!(next_status(Some(Pair), Verdict::Candidate), Some(Candidate));
        assert_eq!(
            next_status(Some(Learned), Verdict::Candidate),
            Some(Learned)
        );
        assert_eq!(next_status(Some(Rejected), Verdict::Learn), Some(Rejected));
        for s in [Learned, Candidate, Pair, Rejected] {
            assert_eq!(Status::parse(s.as_str()), Some(s));
        }
    }

    #[test]
    fn learned_vocabulary_keeps_order_skips_custom_words_and_caps_at_twenty() {
        let words: Vec<String> = (0..30).map(|i| format!("Word{i}")).collect();
        let mut recent = vec!["Jev".to_string(), "jev".to_string(), "Handy".to_string()];
        recent.extend(words);
        let out = learned_vocabulary(&recent, &["handy".to_string()]);
        assert_eq!(out.len(), MAX_LEARNED_PER_DICTATION);
        assert_eq!(out[0], "Jev");
        assert_eq!(out[1], "Word0");
        assert!(!out.iter().any(|w| w.eq_ignore_ascii_case("handy")));
    }
}
