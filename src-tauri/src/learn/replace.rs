//! Replacements: once the user has made the same fix twice, later key-press
//! dictations get it made for them. Where the recogniser writes the old
//! text, the new text is written instead, as the user typed it, and only
//! as a whole token: never inside a longer word, an email, a URL, a path or
//! an identifier.
//!
//! Pure; nothing here logs text.

use regex::{Regex, RegexBuilder};

use super::edit::{is_closing, is_opening, sentence_start_before, Replacement};
use crate::context::terms::is_everyday_word;

/// How a replacement's old side is matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Match {
    /// Ignoring capitals: the old side is not an everyday word ("Jeff"
    /// heard for a rare name), or is two or three words.
    AnyCase,
    /// Only as written, with its capital, and away from the start of a
    /// sentence: the old side is an everyday word that is also a name
    /// ("Frank", "Will"), so "to be frank" is left alone.
    Capitalised,
}

/// One replacement: `from` (as first heard) is written as `to`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rule {
    pub from: String,
    pub to: String,
    pub matching: Match,
}

/// Whether a fix may become a replacement once it is made twice, and how
/// its old side would be matched. The new side must be a name or rare word
/// (`rare`). The old side must be two or three words, or one word that is
/// not everyday by the term picker's rule, or one everyday word that the
/// pasted text had with a capital away from a sentence start at the place
/// the user fixed (`r.heard_at` in `pasted`). A single everyday word
/// written in lowercase or at a sentence start ("she") never becomes a
/// source: it stays a vocabulary hint. Not for scripts written without
/// spaces, where whole words cannot be told apart.
pub fn may_replace(r: &Replacement, pasted: &str, rare: bool) -> Option<Match> {
    if !rare || r.han || r.capitals_only() {
        return None;
    }
    match r.heard.as_slice() {
        [_, _] | [_, _, _] => Some(Match::AnyCase),
        [word] if !is_everyday_word(word) => Some(Match::AnyCase),
        [word] => {
            let capitalised = word.chars().next().is_some_and(char::is_uppercase);
            let before = pasted.get(..r.heard_at)?;
            (capitalised && !sentence_start_before(before)).then_some(Match::Capitalised)
        }
        _ => None,
    }
}

/// A rule with its pattern, compiled once.
#[derive(Debug, Clone)]
struct Compiled {
    rule: Rule,
    pattern: Regex,
}

/// The replacements to make, compiled when the list is read.
#[derive(Debug, Clone, Default)]
pub struct Rules(Vec<Compiled>);

impl Rules {
    /// Compiles `rules`; one whose pattern cannot be built is left out.
    pub fn new(rules: Vec<Rule>) -> Self {
        Self(
            rules
                .into_iter()
                .filter_map(|rule| {
                    let pattern = pattern(&rule)?;
                    Some(Compiled { rule, pattern })
                })
                .collect(),
        )
    }

    /// Writes every rule into `text` in one pass (a replacement's output is
    /// not replaced again; where two overlap, the earlier and then longer
    /// wins). Returns the new text and the rules that fired.
    pub fn apply(&self, text: &str) -> (String, Vec<Rule>) {
        let mut found: Vec<(usize, usize, usize)> = Vec::new();
        for (index, compiled) in self.0.iter().enumerate() {
            let mut at = 0;
            while at <= text.len() {
                let Some(m) = compiled.pattern.find_at(text, at) else {
                    break;
                };
                if may_fire(text, m.start(), m.end(), compiled.rule.matching) {
                    found.push((m.start(), m.end(), index));
                    at = m.end();
                } else {
                    // Look again from the next char.
                    at = m.start() + text[m.start()..].chars().next().map_or(1, char::len_utf8);
                }
            }
        }
        found.sort_by_key(|&(start, end, _)| (start, std::cmp::Reverse(end)));
        let mut out = String::with_capacity(text.len());
        let mut fired: Vec<Rule> = Vec::new();
        let mut copied = 0;
        for (start, end, index) in found {
            if start < copied {
                continue;
            }
            let rule = &self.0[index].rule;
            out.push_str(&text[copied..start]);
            out.push_str(&rule.to);
            copied = end;
            if !fired.contains(rule) {
                fired.push(rule.clone());
            }
        }
        out.push_str(&text[copied..]);
        (out, fired)
    }
}

/// A rule's pattern: its words, separated by spaces or tabs on one line.
fn pattern(rule: &Rule) -> Option<Regex> {
    let words: Vec<String> = rule.from.split_whitespace().map(regex::escape).collect();
    if words.is_empty() || rule.to.trim().is_empty() {
        return None;
    }
    RegexBuilder::new(&words.join("[ \t]+"))
        .case_insensitive(rule.matching == Match::AnyCase)
        .build()
        .ok()
}

/// Whether a match at `text[start..end]` stands as a whole token. Before
/// it: the start, whitespace, or an opening quote or bracket. After it,
/// past an optional possessive 's: the end or whitespace, after any
/// sentence punctuation and closing quotes or brackets. So nothing joined
/// by @ . _ / - : a digit, a letter or a combining accent qualifies. A
/// `Capitalised` rule also never fires at the start of a sentence.
fn may_fire(text: &str, start: usize, end: usize, matching: Match) -> bool {
    let before = &text[..start];
    let opens = match before.chars().next_back() {
        None => true,
        Some(c) => c.is_whitespace() || is_opening(c),
    };
    if !opens || (matching == Match::Capitalised && sentence_start_before(before)) {
        return false;
    }
    let mut rest = &text[end..];
    for possessive in ["'s", "\u{2019}s"] {
        if let Some(after) = rest.strip_prefix(possessive) {
            if closes(after) {
                return true;
            }
        }
    }
    rest = rest.trim_start_matches(|c: char| is_sentence_punctuation(c) || is_closing(c));
    // Punctuation the token ends with, then the end or a space: "Jeff."
    // and "(Jeff)," but not "jeff.com" or "jeff:8080".
    closes(rest) && !text[end..].starts_with(is_combining)
}

fn closes(rest: &str) -> bool {
    rest.chars().next().is_none_or(char::is_whitespace)
}

fn is_sentence_punctuation(c: char) -> bool {
    matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '\u{2026}')
}

/// A combining mark: part of the word before it.
fn is_combining(c: char) -> bool {
    matches!(c,
        '\u{0300}'..='\u{036F}'
        | '\u{1AB0}'..='\u{1AFF}'
        | '\u{1DC0}'..='\u{1DFF}'
        | '\u{20D0}'..='\u{20FF}'
        | '\u{FE20}'..='\u{FE2F}')
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learn::edit::{shape, worth_learning, Shape};

    fn rule(from: &str, to: &str, matching: Match) -> Rule {
        Rule {
            from: from.into(),
            to: to.into(),
            matching,
        }
    }

    fn apply(text: &str, rules: &[Rule]) -> String {
        Rules::new(rules.to_vec()).apply(text).0
    }

    fn fix(pasted: &str, now: &str) -> Option<Match> {
        let Shape::Edits(mut r) = shape(pasted, now) else {
            panic!("not an edit");
        };
        let r = r.remove(0);
        may_replace(&r, pasted, worth_learning(&r, now))
    }

    #[test]
    fn which_fixes_may_become_replacements() {
        assert_eq!(
            fix(
                "Can you ask Kaitlin about it?",
                "Can you ask Kaitlynn about it?"
            ),
            Some(Match::AnyCase)
        );
        assert_eq!(
            fix(
                "Can you ask Frank about it?",
                "Can you ask Franck about it?"
            ),
            Some(Match::Capitalised)
        );
        assert_eq!(fix("I think she said so", "I think Xi said so"), None);
        assert_eq!(
            fix(
                "We moved the data to super base last week",
                "We moved the data to Supabase last week"
            ),
            Some(Match::AnyCase)
        );
        // An everyday new word is never written in.
        assert_eq!(fix("we use the big one", "we use the large one"), None);
        // A sentence-initial everyday word is no source.
        assert_eq!(fix("Frank said so.", "Franck said so."), None);
        assert_eq!(
            fix("I asked Will about it", "I asked Willem about it"),
            Some(Match::Capitalised)
        );
        assert_eq!(fix("Will you come?", "Willem you come?"), None);
        // Not everyday by the word list: any capitals.
        assert_eq!(
            fix("so Kaitlin said", "so Kaitlynn said"),
            Some(Match::AnyCase)
        );
    }

    #[test]
    fn the_capital_is_judged_where_the_fix_was() {
        // "She" starts the sentence it was fixed in; "Sheets" elsewhere is
        // mid-sentence and must not count.
        let pasted = "Open the Sheets file. She said it was fine";
        assert_eq!(
            fix(pasted, "Open the Sheets file. Xi said it was fine"),
            None
        );
        // A sentence also starts after a closing quote or bracket.
        for pasted in [
            "He asked \"ready?\" Frank nodded",
            "It was done (finally.) Frank nodded",
            "We waited\u{2026} Frank nodded",
        ] {
            let now = pasted.replace("Frank", "Franck");
            assert_eq!(fix(pasted, &now), None, "{pasted}");
        }
    }

    #[test]
    fn an_everyday_name_is_replaced_only_capitalised_mid_sentence() {
        let rules = [
            rule("Frank", "Franck", Match::Capitalised),
            rule("Will", "Wil", Match::Capitalised),
        ];
        assert_eq!(
            apply("to be frank, I will ask Frank and Will", &rules),
            "to be frank, I will ask Franck and Wil"
        );
        assert_eq!(
            apply("Frank said so. Will too", &rules),
            "Frank said so. Will too"
        );
        assert_eq!(
            apply("He asked \"why?\" Will said no", &rules),
            "He asked \"why?\" Will said no"
        );
    }

    #[test]
    fn a_rare_old_word_matches_ignoring_capitals() {
        let rules = [
            rule("Kaitlin", "Kaitlynn", Match::AnyCase),
            rule("super base", "Supabase", Match::AnyCase),
        ];
        let (out, fired) =
            Rules::new(rules.to_vec()).apply("kaitlin and KAITLIN, Kaitlins, and Super \tbase too");
        assert_eq!(out, "Kaitlynn and Kaitlynn, Kaitlins, and Supabase too");
        assert_eq!(fired, rules);
        assert_eq!(apply("Kaitlin's car", &rules), "Kaitlynn's car");
        assert_eq!(apply("Ask superbase", &rules), "Ask superbase");
    }

    #[test]
    fn a_multi_word_old_side_never_spans_a_line_break() {
        let rules = [rule("super base", "Supabase", Match::AnyCase)];
        assert_eq!(apply("use super\nbase", &rules), "use super\nbase");
        assert_eq!(apply("use super\r\nbase", &rules), "use super\r\nbase");
    }

    #[test]
    fn emails_urls_paths_and_identifiers_are_left_alone() {
        let rules = [rule("jeff", "Jev", Match::AnyCase)];
        for text in [
            "mail jeff@example.com now",
            "see github.com/jeff now",
            "run jeff_bot now",
            "open /home/jeff/notes",
            "the jeff-bot thing",
            "host jeff.local now",
            "port jeff:8080 now",
            "jeff2 is the name",
            "@jeff said",
            "jeffe\u{0301} too",
            "jeff\u{0301} too",
        ] {
            assert_eq!(apply(text, &rules), text, "{text}");
        }
        assert_eq!(
            apply("(jeff), \"jeff\", jeff. jeff?! jeff's", &rules),
            "(Jev), \"Jev\", Jev. Jev?! Jev's"
        );
    }

    #[test]
    fn never_fires_inside_a_longer_word() {
        let rules = [rule("cat", "Kat", Match::AnyCase)];
        assert_eq!(
            apply("concat cats scat cat.", &rules),
            "concat cats scat Kat."
        );
    }

    #[test]
    fn a_replacement_is_not_replaced_again() {
        let rules = [
            rule("Jeff", "Jev", Match::AnyCase),
            rule("Jev", "Jeff", Match::AnyCase),
        ];
        assert_eq!(apply("Jeff and Jev", &rules), "Jev and Jeff");
    }
}
