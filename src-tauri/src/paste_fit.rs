//! Handy++: fits a dictation to the place it is pasted into: a space before
//! it when it would run on to the text before the caret, and a space after
//! it when it would run into what follows. The dictation itself and the
//! text already in the field are never changed. Pure; the field is read by
//! `context::collector::read_around_caret`.

/// The field's text just before the caret (or the selection the paste
/// replaces) and just after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Around<'a> {
    pub before: &'a str,
    pub after: &'a str,
}

/// What to paste.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitted {
    /// The dictation with any spaces added around it.
    pub text: String,
    pub space_before: bool,
    pub space_after: bool,
}

/// Whether the field may be read before the paste, by how the dictation's
/// screen capture went at the key press: not when the capture was off or
/// refused (no permission, secure input or field, an excluded app, Handy++
/// itself); yes when it ran, found no focus or ran out of time, since the
/// read makes the same checks again.
pub fn may_read_field(capture_skipped: Option<crate::context::SkipReason>) -> bool {
    use crate::context::SkipReason;
    matches!(
        capture_skipped,
        None | Some(SkipReason::NoFocus | SkipReason::Timeout)
    )
}

/// Today's behaviour, for a field that could not be read: the dictation as
/// it is, plus a trailing space when the setting asks for one.
pub fn unfitted(text: &str, append_trailing_space: bool) -> Fitted {
    Fitted {
        text: if append_trailing_space {
            format!("{text} ")
        } else {
            text.to_string()
        },
        space_before: false,
        space_after: append_trailing_space,
    }
}

/// Fits `text` between `around.before` and `around.after`.
/// `append_trailing_space` is the setting of that name.
pub fn fit(text: &str, around: Around<'_>, append_trailing_space: bool) -> Fitted {
    if text.trim().is_empty() {
        return unfitted(text, append_trailing_space);
    }
    let space_before = needs_leading_space(around.before, text);
    let space_after = needs_trailing_space(text, around.after, append_trailing_space);
    let mut out = String::with_capacity(text.len() + 2);
    if space_before {
        out.push(' ');
    }
    out.push_str(text);
    if space_after {
        out.push(' ');
    }
    Fitted {
        text: out,
        space_before,
        space_after,
    }
}

/// Sentence punctuation and closing brackets and quotes: what follows them
/// takes a space.
fn closes(c: char) -> bool {
    matches!(
        c,
        '.' | ',' | ';' | ':' | '!' | '?' | '…' | '%' | ')' | ']' | '}' | '”' | '’'
    )
}

fn opening_bracket(c: char) -> bool {
    matches!(c, '(' | '[' | '{')
}

/// Whether two characters next to each other take a space between them, by
/// the same rule as joining chunk transcripts: never when either side is a
/// script written without spaces (Chinese, Japanese, Thai) or its
/// punctuation.
fn spaced(left: char, right: char) -> bool {
    let (l, r) = (left.to_string(), right.to_string());
    crate::audio_toolkit::chunking::join_transcripts(&[l.as_str(), r.as_str()])
        .chars()
        .count()
        == 3
}

/// Most UTF-16 units of the field read before the caret. A shorter read
/// reached the start of the field.
pub const READ_BEFORE_UNITS: usize = 200;

fn is_line_break(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

/// The text before the caret on its line, and whether it reaches the line's
/// start: a line break was read, or the read reached the field's start.
fn current_line(before: &str) -> (&str, bool) {
    match before.rfind(is_line_break) {
        Some(at) => (&before[at..], true),
        None => (before, before.encode_utf16().count() < READ_BEFORE_UNITS),
    }
}

/// Whether `line` ends in a short elided word and its apostrophe: one or two
/// letters, or "qu", after a space or the line's start ("l’", "d'", "qu'").
fn ends_in_elision(line: &str, line_start_known: bool) -> bool {
    let body = line.strip_suffix(['\'', '’']).unwrap_or(line);
    let word_start = body
        .char_indices()
        .rev()
        .find(|(_, c)| !c.is_alphabetic())
        .map_or(0, |(at, c)| at + c.len_utf8());
    let word = &body[word_start..];
    let after_space_or_start = match body[..word_start].chars().next_back() {
        Some(c) => c.is_whitespace(),
        None => line_start_known,
    };
    after_space_or_start
        && ((1..=2).contains(&word.chars().count()) || word.eq_ignore_ascii_case("qu"))
}

/// Whether the character before the caret ends a word or a sentence, so
/// the dictation needs a space after it: a letter, a digit, sentence
/// punctuation or a closing bracket or quote. A straight `"` closes when its
/// line, read back to the line's start, holds an even number of them;
/// otherwise it opens. An apostrophe after a letter or digit takes a space
/// unless it ends a short elided word ("l’homme"). Anything else (`@ # / *
/// _ =`, opening brackets and quotes, `»` and `›`, which open quotes in
/// German) gets no space, as before.
fn ends_a_word(before: &str) -> bool {
    let mut chars = before.chars().rev();
    let Some(last) = chars.next() else {
        return false;
    };
    let (line, line_start_known) = current_line(before);
    match last {
        '"' => line_start_known && line.matches('"').count().is_multiple_of(2),
        '\'' | '’' if ends_in_elision(line, line_start_known) => false,
        '\'' => chars.next().is_some_and(char::is_alphanumeric),
        c => c.is_alphanumeric() || closes(c),
    }
}

fn needs_leading_space(before: &str, text: &str) -> bool {
    let (Some(last), Some(first)) = (before.chars().next_back(), text.chars().next()) else {
        return false;
    };
    if first.is_whitespace() || closes(first) || !ends_a_word(before) {
        return false;
    }
    spaced(last, first)
}

fn needs_trailing_space(text: &str, after: &str, append_trailing_space: bool) -> bool {
    let Some(last) = text.chars().next_back() else {
        return false;
    };
    if last.is_whitespace() {
        return false;
    }
    match after.chars().next() {
        Some(next) if next.is_whitespace() => false,
        // The setting adds one wherever no space follows, as it always has.
        _ if append_trailing_space => true,
        Some(next) if next.is_alphanumeric() || opening_bracket(next) => spaced(last, next),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(before: &str, text: &str, after: &str) -> String {
        fit(text, Around { before, after }, false).text
    }

    fn run_on(before: &str, text: &str, after: &str) -> String {
        fit(text, Around { before, after }, true).text
    }

    #[test]
    fn a_second_sentence_gets_a_space() {
        assert_eq!(run("First one.", "Second one.", ""), " Second one.");
        assert_eq!(run("Is it?", "Yes.", ""), " Yes.");
        assert_eq!(run("Done!", "Next.", ""), " Next.");
        assert_eq!(run("see (below)", "Then go.", ""), " Then go.");
        assert_eq!(run("100%", "Sure.", ""), " Sure.");
    }

    #[test]
    fn the_dictation_is_never_changed() {
        assert_eq!(
            run("Hi Sam", "The report is ready.", ""),
            " The report is ready."
        );
        assert_eq!(run("and", "New York is cold.", ""), " New York is cold.");
        assert_eq!(run("first,", "Then the rest.", ""), " Then the rest.");
        assert_eq!(run("und", "Der Hund.", ""), " Der Hund.");
    }

    #[test]
    fn nothing_is_added_at_the_start_of_the_field_or_a_line() {
        assert_eq!(run("", "Hello there.", ""), "Hello there.");
        assert_eq!(run("Dear Sam,\n", "Thanks.", ""), "Thanks.");
        assert_eq!(run("First. ", "Second.", ""), "Second.");
        assert_eq!(run("a\t", "Then.", ""), "Then.");
    }

    #[test]
    fn no_space_after_symbols_and_opening_brackets() {
        for before in [
            "@", "#", "$", "/", "~", "\\", "`", "**", "_", "=", "<", "(", "[", "{", "“", "‘", "-",
        ] {
            assert_eq!(run(before, "Important", ""), "Important", "{before}");
        }
        assert_eq!(run("cc @", "Sam", ""), "Sam");
        assert_eq!(run("「", "你好", ""), "你好");
    }

    #[test]
    fn straight_quotes_open_or_close_by_count() {
        assert_eq!(run("class=\"", "Foo", ""), "Foo");
        assert_eq!(run("he said \"", "Yes.", ""), "Yes.");
        assert_eq!(run("He said \"no.\"", "Then left.", ""), " Then left.");
        assert_eq!(run("the users'", "Data.", ""), " Data.");
        assert_eq!(run("'", "Quoted.", ""), "Quoted.");
        assert_eq!(run("say '", "Hi.", ""), "Hi.");
    }

    #[test]
    fn a_straight_quote_is_counted_on_its_own_line_only() {
        // An odd quote on an earlier line does not flip this one.
        assert_eq!(run("a \"b\nHe said \"no\"", "Then.", ""), " Then.");
        assert_eq!(run("a \"b\" c\nsay \"", "Hi.", ""), "Hi.");
        // A full read with no line break does not reach the line's start:
        // the quote counts as opening.
        let long = format!("{}\"done\"", "x".repeat(READ_BEFORE_UNITS));
        assert_eq!(run(&long, "Then.", ""), "Then.");
    }

    #[test]
    fn a_short_elided_word_stays_joined() {
        assert_eq!(run("l’", "homme", ""), "homme");
        assert_eq!(run("C'est l'", "Homme", ""), "Homme");
        assert_eq!(run("je pense qu’", "il vient", ""), "il vient");
        assert_eq!(run("Qu'", "est-ce", ""), "est-ce");
        assert_eq!(run("\nd'", "accord", ""), "accord");
        // Longer words: an apostrophe or a closing quote.
        assert_eq!(run("the users'", "Data.", ""), " Data.");
        assert_eq!(run("the users’", "Data.", ""), " Data.");
        assert_eq!(run("it was ‘done’", "Then.", ""), " Then.");
        // Not after a space or the line's start.
        assert_eq!(run("x-l'", "Then.", ""), " Then.");
    }

    #[test]
    fn guillemets_pointing_right_open_german_quotes() {
        assert_eq!(run("Er sagte »", "Ja.", ""), "Ja.");
        assert_eq!(run("Er sagte ›", "Ja.", ""), "Ja.");
        assert_eq!(run("« Oui »", "Alors.", ""), "Alors.");
    }

    #[test]
    fn no_space_before_punctuation_the_dictation_starts_with() {
        assert_eq!(run("and so on", ", right?", ""), ", right?");
        assert_eq!(run("wait", "...", ""), "...");
    }

    #[test]
    fn cjk_follows_the_chunk_join_rule() {
        assert_eq!(run("我们明天", "开会。", ""), "开会。");
        assert_eq!(run("我们用", "Python", ""), "Python");
        assert_eq!(run("Use", "日本語", ""), "日本語");
        assert_eq!(run("。", "Next.", ""), "Next.");
        assert_eq!(run("", "你好", "世界"), "你好");
    }

    #[test]
    fn a_trailing_space_before_a_word_or_an_opening_bracket() {
        assert_eq!(run("", "Hello.", "World"), "Hello. ");
        assert_eq!(run("", "Hello.", "42 items"), "Hello. ");
        assert_eq!(run("", "Details", "(see below)"), "Details ");
        assert_eq!(run("", "Hello.", " World"), "Hello.");
        assert_eq!(run("", "Hello", ", world"), "Hello");
        assert_eq!(run("", "Hello", "\nNext"), "Hello");
        assert_eq!(run("", "Hello.", ""), "Hello.");
    }

    #[test]
    fn the_trailing_space_setting_keeps_its_meaning() {
        assert_eq!(run_on("", "Hello.", ""), "Hello. ");
        assert_eq!(run_on("", "Hello", ","), "Hello ");
        assert_eq!(run_on("", "Hello.", ")"), "Hello. ");
        assert_eq!(run_on("", "Hello.", " more"), "Hello.");
        assert_eq!(run_on("", "Hello.", "\n"), "Hello.");
        assert_eq!(run_on("Done.", "Next.", "World"), " Next. ");
    }

    #[test]
    fn an_empty_dictation_is_left_as_today() {
        assert_eq!(run_on("abc", "", "def"), " ");
        assert_eq!(run("abc", "  ", "def"), "  ");
    }

    #[test]
    fn a_refused_capture_means_no_read() {
        use crate::context::SkipReason;
        assert!(may_read_field(None));
        assert!(may_read_field(Some(SkipReason::Timeout)));
        assert!(may_read_field(Some(SkipReason::NoFocus)));
        for refused in [
            SkipReason::Disabled,
            SkipReason::NoPermission,
            SkipReason::SecureInput,
            SkipReason::SecureField,
            SkipReason::ExcludedApp,
            SkipReason::OwnApp,
            SkipReason::Unsupported,
        ] {
            assert!(!may_read_field(Some(refused)), "{refused:?}");
        }
    }

    #[test]
    fn unfitted_is_todays_behaviour() {
        assert_eq!(unfitted("Hi.", true).text, "Hi. ");
        assert_eq!(unfitted("Hi.", false).text, "Hi.");
    }
}
