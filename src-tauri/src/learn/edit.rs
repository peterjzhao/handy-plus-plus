//! What the user changed in pasted text, and whether a change looks like a
//! fix of a mishearing: the shape of the edit, whether the recording agrees
//! (the decision half of the recording check), whether the new word is a
//! name or rare term, and a spelling-based sound match used only when the
//! recording could not be checked.
//!
//! Pure functions; nothing here logs text.

use crate::audio_toolkit::text::sound_alike_score;
use crate::context::terms::{extract_terms, may_be_name};
use crate::context::DictationContext;
use strsim::levenshtein;

/// Most words on either side of one replacement.
const MAX_REPLACED_WORDS: usize = 3;
/// More places changed than this is a rewrite.
const MAX_PLACES: usize = 2;
/// More of the words replaced than this is a rewrite.
const MAX_CHANGED_SHARE: f64 = 0.30;
/// More of the words inserted or deleted than this is a rewrite.
const MAX_INSERTED_SHARE: f64 = 0.50;
/// Longest side of a stored pair, in characters; longer swaps (and runs of
/// script without spaces) are not kept.
const MAX_STORED_CHARS: usize = 24;
/// The share above is taken of at least this many words, so a short
/// dictation can still have one name fixed (one word of "Hi Jeff" is 50%).
const MIN_SHARE_BASE: usize = 10;
/// Longest text compared word by word; anything longer is not judged.
const MAX_TOKENS: usize = 1_500;

/// Highest [`sound_alike_score`] that counts as "sounds like it".
///
/// Used only when the recording could not be checked, where a pass learns
/// at once, so it is kept tight. Picked with the tests below: the
/// mishearings score at most 0.15 ("Jeff" to "Jev" 0.15, "collab" to
/// "Colab" 0.05, "Charge B" to "ChargeBee" 0.07) and the changes of mind at
/// least 0.8 or are refused on length ("big" to "large" 1.0, "tomorrow" to
/// "Friday" 1.0, "use" to "utilize" too long). A misheard first letter,
/// which Soundex does not forgive, fails it ("Cooper" to "Kuper" 0.5) and
/// waits for a second sighting instead.
pub const SOUND_THRESHOLD: f64 = 0.4;

/// One word as compared: the text between spaces with the punctuation at
/// its ends taken off, or a single Chinese character.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    pub key: String,
    pub han: bool,
    /// Byte offset of `key` in the text it came from.
    pub at: usize,
}

/// Whether `c` is a Chinese (Han) character.
pub fn is_han(c: char) -> bool {
    matches!(c,
        '\u{4E00}'..='\u{9FFF}'
        | '\u{3400}'..='\u{4DBF}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{20000}'..='\u{2A6DF}'
        | '\u{2A700}'..='\u{2EBEF}')
}

/// The words of `text`, in order. Punctuation-only pieces are dropped, so a
/// change of punctuation or spacing changes no word.
pub fn words(text: &str) -> Vec<Word> {
    fn flush(text: &str, from: Option<usize>, to: usize, out: &mut Vec<Word>) {
        let Some(from) = from else { return };
        let piece = &text[from..to];
        let lead = piece.len()
            - piece
                .trim_start_matches(|c: char| !c.is_alphanumeric())
                .len();
        let key = piece.trim_matches(|c: char| !c.is_alphanumeric());
        if !key.is_empty() {
            out.push(Word {
                key: key.to_string(),
                han: false,
                at: from + lead,
            });
        }
    }
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        if c.is_whitespace() {
            flush(text, start.take(), i, &mut out);
        } else if is_han(c) {
            flush(text, start.take(), i, &mut out);
            out.push(Word {
                key: c.to_string(),
                han: true,
                at: i,
            });
        } else if start.is_none() {
            start = Some(i);
        }
    }
    flush(text, start, text.len(), &mut out);
    out
}

/// One place where words were swapped for other words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replacement {
    /// The words as pasted.
    pub heard: Vec<String>,
    /// The words the user typed in their place.
    pub said: Vec<String>,
    /// The unchanged word just before, `None` at the start of the text.
    pub left: Option<String>,
    /// The unchanged word just after, `None` at the end of the text.
    pub right: Option<String>,
    /// Both sides are Chinese characters only (joined without spaces).
    pub han: bool,
    /// Byte offset of the first heard word in the pasted text.
    pub heard_at: usize,
}

impl Replacement {
    /// The heard words as one phrase.
    pub fn heard_phrase(&self) -> String {
        join(&self.heard, self.han)
    }

    /// The new words as one phrase, as they would be learned.
    pub fn said_phrase(&self) -> String {
        join(&self.said, self.han)
    }

    /// Only capitals differ ("jev" to "Jev").
    pub fn capitals_only(&self) -> bool {
        self.heard_phrase().to_lowercase() == self.said_phrase().to_lowercase()
    }
}

fn join(words: &[String], han: bool) -> String {
    words.join(if han { "" } else { " " })
}

/// The shape of an edit (test 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Shape {
    /// No word changed.
    Unchanged,
    /// Too many places or too many words changed: the user rewrote it.
    Rewrite,
    /// The replacements found; insertions, deletions and text added before
    /// or after are left out, so this may be empty.
    Edits(Vec<Replacement>),
}

/// Compares the pasted text with what the field now holds in its place.
///
/// Places are the replacements only, at most [`MAX_PLACES`], and the words
/// they replace at most [`MAX_CHANGED_SHARE`] of the text. Words inserted
/// or deleted around them do not count as places; the edit is a rewrite
/// only when they pass [`MAX_INSERTED_SHARE`]. Text added before or after
/// the pasted words is no edit of them.
pub fn shape(pasted: &str, now: &str) -> Shape {
    let old = words(pasted);
    let new = words(now);
    if old.len() > MAX_TOKENS || new.len() > MAX_TOKENS {
        return Shape::Rewrite;
    }
    let mut hunks = hunks(&old, &new);
    if hunks
        .first()
        .is_some_and(|h| h.old.is_empty() && h.old.start == 0)
    {
        hunks.remove(0);
    }
    if hunks
        .last()
        .is_some_and(|h| h.old.is_empty() && h.old.start == old.len())
    {
        hunks.pop();
    }
    if hunks.is_empty() {
        return Shape::Unchanged;
    }
    let mut swaps: Vec<Hunk> = Vec::new();
    let mut inserted_or_deleted = 0;
    for hunk in hunks {
        let swap = best_alignment(&old, &new, &hunk);
        inserted_or_deleted +=
            (hunk.old.len() - swap.old.len()) + (hunk.new.len() - swap.new.len());
        if !swap.old.is_empty() {
            swaps.push(swap);
        }
    }
    let base = old.len().max(MIN_SHARE_BASE) as f64;
    let replaced: usize = swaps.iter().map(|h| h.old.len().max(h.new.len())).sum();
    if swaps.len() > MAX_PLACES
        || replaced as f64 > MAX_CHANGED_SHARE * base
        || inserted_or_deleted as f64 > MAX_INSERTED_SHARE * base
    {
        return Shape::Rewrite;
    }
    let replacements = swaps
        .into_iter()
        .filter_map(|h| {
            let heard = &old[h.old.clone()];
            let said = &new[h.new.clone()];
            if heard.len() > MAX_REPLACED_WORDS || said.len() > MAX_REPLACED_WORDS {
                return None;
            }
            let han = heard.iter().chain(said).all(|w| w.han);
            let mut r = Replacement {
                heard: heard.iter().map(|w| w.key.clone()).collect(),
                said: said.iter().map(|w| w.key.clone()).collect(),
                left: h.old.start.checked_sub(1).map(|i| old[i].key.clone()),
                right: old.get(h.old.end).map(|w| w.key.clone()),
                han,
                heard_at: heard[0].at,
            };
            strip_possessive(&mut r.heard);
            strip_possessive(&mut r.said);
            let fits = |p: String| !p.is_empty() && p.chars().count() <= MAX_STORED_CHARS;
            (r.heard != r.said && fits(r.heard_phrase()) && fits(r.said_phrase())).then_some(r)
        })
        .collect();
    Shape::Edits(replacements)
}

/// Inside a changed run whose sides differ in length, the swap may be
/// fewer words with the rest inserted or deleted at one end ("Jeff" to
/// "Jev now"). The run itself or one trimmed at either end, whichever
/// sounds closest; the run itself when none can be scored.
fn best_alignment(old: &[Word], new: &[Word], hunk: &Hunk) -> Hunk {
    let (a, b) = (hunk.old.len(), hunk.new.len());
    if a == 0 || b == 0 {
        return Hunk {
            old: hunk.old.start..hunk.old.start,
            new: hunk.new.start..hunk.new.start,
        };
    }
    if a == b {
        return hunk.clone();
    }
    let n = a.min(b);
    let (o, w) = (&hunk.old, &hunk.new);
    let options = if a > b {
        vec![
            hunk.clone(),
            Hunk {
                old: o.start..o.start + n,
                new: w.clone(),
            },
            Hunk {
                old: o.end - n..o.end,
                new: w.clone(),
            },
        ]
    } else {
        vec![
            hunk.clone(),
            Hunk {
                old: o.clone(),
                new: w.start..w.start + n,
            },
            Hunk {
                old: o.clone(),
                new: w.end - n..w.end,
            },
        ]
    };
    let score = |h: &Hunk| {
        let heard: Vec<&str> = old[h.old.clone()].iter().map(|w| w.key.as_str()).collect();
        let said: Vec<&str> = new[h.new.clone()].iter().map(|w| w.key.as_str()).collect();
        sound_alike_score(&heard, &said).unwrap_or(f64::INFINITY)
    };
    options
        .into_iter()
        .map(|h| (score(&h), h))
        .fold(None::<(f64, Hunk)>, |best, (sc, h)| match best {
            Some((b, _)) if b <= sc => best,
            _ => Some((sc, h)),
        })
        .map(|(_, h)| h)
        .unwrap_or_else(|| hunk.clone())
}

/// Drops a trailing possessive from the last word ("Jev's" gives "Jev").
fn strip_possessive(words: &mut [String]) {
    if let Some(last) = words.last_mut() {
        for suffix in ["'s", "\u{2019}s", "'S", "\u{2019}S"] {
            if let Some(stem) = last.strip_suffix(suffix) {
                if !stem.is_empty() {
                    *last = stem.to_string();
                }
                break;
            }
        }
    }
}

/// A run of changed words: `old` in the pasted words, `new` in the field's.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Hunk {
    old: std::ops::Range<usize>,
    new: std::ops::Range<usize>,
}

/// The changed runs between `old` and `new`, by longest common subsequence
/// of the word keys (capitals count).
fn hunks(old: &[Word], new: &[Word]) -> Vec<Hunk> {
    let (n, m) = (old.len(), new.len());
    // lcs[i][j]: common length of old[i..] and new[j..].
    let mut lcs = vec![vec![0_u16; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            lcs[i][j] = if old[i].key == new[j].key {
                lcs[i + 1][j + 1] + 1
            } else {
                lcs[i + 1][j].max(lcs[i][j + 1])
            };
        }
    }
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    let (mut start_i, mut start_j) = (0, 0);
    let mut open = false;
    while i < n || j < m {
        if i < n && j < m && old[i].key == new[j].key {
            if open {
                out.push(Hunk {
                    old: start_i..i,
                    new: start_j..j,
                });
                open = false;
            }
            i += 1;
            j += 1;
            continue;
        }
        if !open {
            (start_i, start_j, open) = (i, j, true);
        }
        if j < m && (i == n || lcs[i][j + 1] >= lcs[i + 1][j]) {
            j += 1;
        } else {
            i += 1;
        }
    }
    if open {
        out.push(Hunk {
            old: start_i..n,
            new: start_j..m,
        });
    }
    out
}

/// The new words sound like the old ones by spelling (Soundex and edit
/// distance). Not a gate: it fails real sound-alikes spelled differently
/// ("she" and "Xi"), so it counts only when the recording check could not
/// run.
pub fn sounds_alike(r: &Replacement) -> bool {
    let heard: Vec<&str> = r.heard.iter().map(String::as_str).collect();
    let said: Vec<&str> = r.said.iter().map(String::as_str).collect();
    sound_alike_score(&heard, &said).is_some_and(|score| score <= SOUND_THRESHOLD)
}

/// The new words hold a name or rare term by the term picker's own rule,
/// read in the text they now sit in (`now`), so a capital at the start of a
/// sentence is judged the way the picker judges it on screen. (The picker
/// does not mine Chinese, so Chinese words count as everyday.)
pub fn worth_learning(r: &Replacement, now: &str) -> bool {
    let ctx = DictationContext {
        text_before: now.to_string(),
        ..Default::default()
    };
    if typed_as_name(r, now) {
        return true;
    }
    let terms = extract_terms(&ctx, &[], 200);
    let said: Vec<String> = r.said.iter().map(|w| w.to_lowercase()).collect();
    terms.iter().any(|term| {
        let term_words: Vec<String> = words(term)
            .into_iter()
            .map(|w| w.key.to_lowercase())
            .collect();
        said.iter().any(|w| term_words.contains(w))
            || term.to_lowercase() == r.said_phrase().to_lowercase()
    })
}

/// The user typed the new word with a capital, in place of a word without
/// one, away from the start of a sentence ("she" to "Xi"), and the picker's
/// stoplists do not rule it out as a name.
fn typed_as_name(r: &Replacement, now: &str) -> bool {
    let (Some(first), Some(left)) = (r.said.first(), r.left.as_deref()) else {
        return false;
    };
    let heard_capitalised = r
        .heard
        .first()
        .is_some_and(|w| w.chars().next().is_some_and(char::is_uppercase));
    if heard_capitalised || !may_be_name(first, &r.heard_phrase()) {
        return false;
    }
    // The text just before the new word, in the edited text.
    let phrase = r.said_phrase();
    now.match_indices(&phrase).any(|(at, _)| {
        let before = &now[..at];
        let left_word = before
            .trim_end()
            .trim_end_matches(|c: char| !c.is_alphanumeric())
            .ends_with(left);
        left_word && !sentence_start_before(before)
    })
}

/// Whether text following `before` starts a sentence: nothing before it, a
/// line break, or a sentence end (. ! ? : or an ellipsis) just before it,
/// with any closing quotes or brackets in between (`"ready?" She`).
pub(crate) fn sentence_start_before(before: &str) -> bool {
    let trimmed = before.trim_end();
    if before[trimmed.len()..].contains('\n') {
        return true;
    }
    let inner = trimmed.trim_end_matches(is_closing).trim_end();
    if inner.len() < trimmed.len() && before[inner.len()..trimmed.len()].contains('\n') {
        return true;
    }
    inner.is_empty() || inner.ends_with(['.', '!', '?', ':', '\u{2026}', '\n'])
}

/// A closing quote or bracket.
pub(crate) fn is_closing(c: char) -> bool {
    matches!(
        c,
        '"' | '\''
            | ')'
            | ']'
            | '}'
            | '\u{201D}'
            | '\u{2019}'
            | '\u{00BB}'
            | '\u{203A}'
            | '\u{300D}'
            | '\u{300F}'
    )
}

/// An opening quote or bracket.
pub(crate) fn is_opening(c: char) -> bool {
    matches!(
        c,
        '"' | '\''
            | '('
            | '['
            | '{'
            | '\u{201C}'
            | '\u{2018}'
            | '\u{00AB}'
            | '\u{2039}'
            | '\u{300C}'
            | '\u{300E}'
    )
}

/// The decision half of the recording check: `transcript` (the recording
/// transcribed again with the new words offered first) has the new words
/// where the old ones were, next to at least one of the same neighbours.
/// A new word of five or more letters also counts when the transcript has
/// it within one letter, ignoring capitals and accents (the model
/// normalises spelling: "Kaitlyn" for "Kaitlynn"). A change of capitals
/// only needs the exact capitals.
pub fn recording_agrees(r: &Replacement, transcript: &str) -> bool {
    let strict_case = r.capitals_only();
    let same = |got: &str, said: &str| {
        if strict_case {
            return got == said;
        }
        let (got, said) = (fold(got), fold(said));
        got == said || (said.chars().count() >= 5 && levenshtein(&got, &said) <= 1)
    };
    let got: Vec<String> = words(transcript)
        .into_iter()
        .map(|w| {
            let mut one = vec![w.key];
            strip_possessive(&mut one);
            one.pop().unwrap_or_default()
        })
        .collect();
    let len = r.said.len();
    if len == 0 || got.len() < len {
        return false;
    }
    let neighbour = |a: &str, b: &str| fold(a) == fold(b);
    (0..=got.len() - len).any(|start| {
        let found = got[start..start + len]
            .iter()
            .zip(&r.said)
            .all(|(a, b)| same(a, b));
        if !found {
            return false;
        }
        let left_ok = match &r.left {
            None => true,
            Some(left) => start
                .checked_sub(1)
                .is_some_and(|i| neighbour(&got[i], left)),
        };
        let right_ok = match &r.right {
            None => true,
            Some(right) => got.get(start + len).is_some_and(|w| neighbour(w, right)),
        };
        left_ok || right_ok
    })
}

/// Lowercase without accents on Latin letters, for comparing spellings.
fn fold(word: &str) -> String {
    word.to_lowercase()
        .chars()
        .map(|c| match c {
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
            'ç' | 'ć' | 'č' => 'c',
            'ď' | 'đ' => 'd',
            'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ė' | 'ę' | 'ě' => 'e',
            'ğ' => 'g',
            'ì' | 'í' | 'î' | 'ï' | 'ī' | 'į' | 'ı' => 'i',
            'ł' | 'ľ' => 'l',
            'ñ' | 'ń' | 'ň' => 'n',
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ő' => 'o',
            'ř' => 'r',
            'ś' | 'š' | 'ş' => 's',
            'ť' | 'ţ' => 't',
            'ù' | 'ú' | 'û' | 'ü' | 'ū' | 'ů' | 'ű' => 'u',
            'ý' | 'ÿ' => 'y',
            'ź' | 'ż' | 'ž' => 'z',
            other => other,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edits(pasted: &str, now: &str) -> Vec<Replacement> {
        match shape(pasted, now) {
            Shape::Edits(r) => r,
            other => panic!("expected edits, got {other:?}"),
        }
    }

    fn one(pasted: &str, now: &str) -> Replacement {
        let r = edits(pasted, now);
        assert_eq!(r.len(), 1, "{r:?}");
        r.into_iter().next().unwrap()
    }

    fn score(heard: &str, said: &str) -> Option<f64> {
        let h: Vec<&str> = heard.split_whitespace().collect();
        let s: Vec<&str> = said.split_whitespace().collect();
        sound_alike_score(&h, &s)
    }

    #[test]
    fn words_drop_punctuation_and_split_chinese() {
        let keys: Vec<String> = words("Hi, Jeff! 你好 world.")
            .into_iter()
            .map(|w| w.key)
            .collect();
        assert_eq!(keys, ["Hi", "Jeff", "你", "好", "world"]);
        assert!(words("— ... !").is_empty());
    }

    #[test]
    fn a_single_swap_is_a_replacement() {
        let r = one("Can you ask Jeff about it?", "Can you ask Jev about it?");
        assert_eq!(r.heard, ["Jeff"]);
        assert_eq!(r.said, ["Jev"]);
        assert_eq!(r.left.as_deref(), Some("ask"));
        assert_eq!(r.right.as_deref(), Some("about"));
    }

    #[test]
    fn two_swaps_are_two_replacements() {
        let r = edits(
            "Send the collab notebook to Jeff today",
            "Send the Colab notebook to Jev today",
        );
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].said, ["Colab"]);
        assert_eq!(r[1].said, ["Jev"]);
    }

    #[test]
    fn three_places_is_a_rewrite() {
        assert_eq!(
            shape(
                "one two three four five six seven eight nine ten eleven twelve",
                "one TWO three FOUR five SIX seven eight nine ten eleven twelve"
            ),
            Shape::Rewrite
        );
    }

    #[test]
    fn changing_over_thirty_percent_is_a_rewrite() {
        // Two places, but 4 of 10 words.
        assert_eq!(
            shape(
                "we should meet at the cafe on main street later",
                "we could gather at the cafe on main avenue soon"
            ),
            Shape::Rewrite
        );
        // A short dictation keeps room for one fixed name.
        assert_eq!(one("Hi Jeff", "Hi Jev").said, ["Jev"]);
    }

    #[test]
    fn insertions_and_deletions_alone_are_not_replacements() {
        assert_eq!(
            shape("see you at noon", "see you at noon tomorrow"),
            Shape::Unchanged
        );
        assert_eq!(
            shape("see you at noon", "ok see you at noon"),
            Shape::Unchanged
        );
        assert_eq!(
            shape("see you at noon today", "see you at today"),
            Shape::Edits(vec![])
        );
        assert_eq!(
            shape("see you at noon today", "see you really at noon today"),
            Shape::Edits(vec![])
        );
    }

    #[test]
    fn punctuation_and_spacing_are_not_edits() {
        assert_eq!(
            shape("Hello Jeff, how are you", "Hello  Jeff how are you?"),
            Shape::Unchanged
        );
    }

    #[test]
    fn capitals_only_is_a_replacement() {
        let r = one("ask jev about it", "ask Jev about it");
        assert!(r.capitals_only());
        assert!(sounds_alike(&r));
    }

    #[test]
    fn longer_replacements_are_not_taken() {
        assert_eq!(
            shape(
                "please tell a b c d to come by later today because we need to talk about the plan",
                "please tell w x y z to come by later today because we need to talk about the plan"
            ),
            Shape::Edits(vec![])
        );
    }

    #[test]
    fn chinese_text_is_compared_character_by_character() {
        let r = one("我们明天去北经吧", "我们明天去北京吧");
        assert!(r.han);
        assert_eq!(r.heard_phrase(), "经");
        assert_eq!(r.said_phrase(), "京");
    }

    #[test]
    fn sound_scores_used_to_pick_the_threshold() {
        let jeff = score("Jeff", "Jev").unwrap();
        let collab = score("collab", "Colab").unwrap();
        let charge = score("Charge B", "ChargeBee").unwrap();
        let cooper = score("Cooper", "Kuper").unwrap();
        assert!(
            jeff <= 0.15 && collab <= 0.15 && charge <= 0.15,
            "{jeff} {collab} {charge}"
        );
        assert!(cooper > SOUND_THRESHOLD, "{cooper}");
        assert!(score("big", "large").unwrap() >= 0.8);
        assert!(score("tomorrow", "Friday").is_none_or(|s| s >= 0.8));
        assert!(score("use", "utilize").is_none());
    }

    #[test]
    fn mishearings_sound_alike_and_changes_of_mind_do_not() {
        assert!(sounds_alike(&one("ask Jeff now", "ask Jev now")));
        assert!(sounds_alike(&one(
            "open the collab notebook",
            "open the Colab notebook"
        )));
        assert!(sounds_alike(&one(
            "we use Charge B for billing",
            "we use ChargeBee for billing"
        )));
        assert!(!sounds_alike(&one(
            "a big house there",
            "a large house there"
        )));
        assert!(!sounds_alike(&one(
            "we use it daily",
            "we utilize it daily"
        )));
        assert!(!sounds_alike(&one(
            "see you tomorrow at noon",
            "see you Friday at noon"
        )));
    }

    #[test]
    fn names_are_worth_learning_and_everyday_words_are_not() {
        let jev = one("Can you ask Jeff about it", "Can you ask Jev about it");
        assert!(worth_learning(&jev, "Can you ask Jev about it"));
        let colab = one("open the collab notebook", "open the Colab notebook");
        assert!(worth_learning(&colab, "open the Colab notebook"));
        let there = one("put it their please", "put it there please");
        assert!(!worth_learning(&there, "put it there please"));
        // A short name typed with a capital mid-sentence.
        let xi = one(
            "I think she said it was fine",
            "I think Xi said it was fine",
        );
        assert!(worth_learning(&xi, "I think Xi said it was fine"));
        let friday = one("see you tomorrow at noon", "see you Friday at noon");
        assert!(!worth_learning(&friday, "see you Friday at noon"));
        // A capital at a sentence start says nothing.
        let so = one("Done. now we go", "Done. Then we go");
        assert!(!worth_learning(&so, "Done. Then we go"));
    }

    #[test]
    fn the_recording_agrees_when_the_new_word_is_in_place() {
        let r = one("Can you ask Jeff about it", "Can you ask Jev about it");
        assert!(recording_agrees(&r, "Can you ask Jev about it?"));
        assert!(recording_agrees(&r, "can you ask jev, about that"));
        assert!(!recording_agrees(&r, "Can you ask Jeff about it?"));
        // The word elsewhere, with neither neighbour, does not count.
        assert!(!recording_agrees(&r, "Jev can you ask about it"));
    }

    #[test]
    fn capitals_only_needs_the_capitals_from_the_recording() {
        let r = one("ask jev about it", "ask Jev about it");
        assert!(recording_agrees(&r, "ask Jev about it"));
        assert!(!recording_agrees(&r, "ask jev about it"));
    }

    #[test]
    fn insertions_and_deletions_next_to_a_fix_leave_the_swap() {
        let r = one("can you ask Jeff about it", "can you ask Jev now about it");
        assert_eq!(
            (r.heard.clone(), r.said.clone()),
            (vec!["Jeff".into()], vec!["Jev".into()])
        );
        let r = one("can you ask Jeff um about it", "can you ask Jev about it");
        assert_eq!(
            (r.heard.clone(), r.said.clone()),
            (vec!["Jeff".into()], vec!["Jev".into()])
        );
        // Still a two-word swap when it sounds like one.
        let r = one(
            "we use Charge B for billing",
            "we use ChargeBee for billing",
        );
        assert_eq!(r.heard, ["Charge", "B"]);
    }

    #[test]
    fn insertions_and_deletions_are_not_places() {
        // One swap and three insertions elsewhere.
        let r = edits(
            "one two three four five six seven eight nine ten eleven twelve",
            "one two really three four Jev six seven very eight nine ten so eleven twelve",
        );
        assert_eq!(r.len(), 1);
        // Inserting more than half the words is a rewrite.
        assert_eq!(
            shape(
                "one two three four five six seven eight nine ten",
                "one a b two c d three e f four five six seven eight nine ten"
            ),
            Shape::Rewrite
        );
    }

    #[test]
    fn possessives_and_long_runs_are_trimmed_or_dropped() {
        let r = one("is that Jeff's car there", "is that Jev's car there");
        assert_eq!(
            (r.heard_phrase(), r.said_phrase()),
            ("Jeff".into(), "Jev".into())
        );
        assert_eq!(
            shape(
                "the word abcdefghijklmnopqrstuvwxy is long",
                "the word bcdefghijklmnopqrstuvwxyz is long"
            ),
            Shape::Edits(vec![])
        );
    }

    #[test]
    fn a_change_of_capitals_is_not_a_name() {
        assert!(may_be_name("Xi", "she"));
        assert!(!may_be_name("The", "the"));
        assert!(!may_be_name("VERY", "very"));
        assert!(!may_be_name("She", "she"));
        let the = one("and then the cat sat", "and then The cat sat");
        assert!(!worth_learning(&the, "and then The cat sat"));
    }

    #[test]
    fn near_spellings_of_long_words_agree() {
        let r = one("please email Caitlin today", "please email Kaitlynn today");
        assert!(recording_agrees(&r, "please email Kaitlyn today"));
        assert!(!recording_agrees(&r, "please email Caitlin today"));
        // Short words need the exact word, accents aside.
        let r = one("tell Joe hello", "tell Zoë hello");
        assert!(recording_agrees(&r, "tell zoe hello"));
        let r = one("ask Jeff about it", "ask Jev about it");
        assert!(!recording_agrees(&r, "ask Jef about it"));
    }
}
