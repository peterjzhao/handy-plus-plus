//! Finding the pasted text in a field and following it as the user edits:
//! the text just before and just after it are kept as anchors, and each new
//! read of the field takes what lies between them. Pure. Matching works in
//! chars; positions are kept in the field's UTF-16 units, because a read
//! may cover only part of the field.

/// Most characters kept on each side of the pasted text.
pub const ANCHOR_CHARS: usize = 40;
/// Whitespace allowed between the pasted text and the caret (the trailing
/// space Handy can add).
const MAX_GAP_TO_CARET: usize = 2;

/// One read of (part of) a field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece<'a> {
    pub text: &'a str,
    /// Where `text` starts in the field, in UTF-16 units.
    pub base: usize,
    /// `text` begins where the field begins.
    pub at_start: bool,
    /// `text` ends where the field ends.
    pub at_end: bool,
}

impl<'a> Piece<'a> {
    /// A whole field.
    #[cfg(test)]
    pub fn whole(text: &'a str) -> Self {
        Self {
            text,
            base: 0,
            at_start: true,
            at_end: true,
        }
    }
}

/// Where the pasted text sits, by what surrounds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Anchors {
    /// Up to [`ANCHOR_CHARS`] characters just before the pasted text; empty
    /// when it starts the field.
    before: Vec<char>,
    /// Up to [`ANCHOR_CHARS`] characters just after it; empty when it ends
    /// the field.
    after: Vec<char>,
    /// `before` reached the start of the field: it is matched only there.
    before_at_edge: bool,
    /// `after` reached the end of the field: it is matched only there.
    after_at_edge: bool,
    /// Where the text between the anchors started at the last read and how
    /// long it was, in field units, to choose between repeats.
    last_start: usize,
    last_len: usize,
    /// Longest the text between the anchors may grow to, in chars.
    max_span: usize,
    /// A space next to the paste was left out of `before` / `after`.
    before_shortened: bool,
    after_shortened: bool,
    /// The first and last characters of the span as last seen.
    span_first: char,
    span_last: char,
}

/// The text between the anchors in one read, and where it is in the field
/// (UTF-16 units).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    /// Trimmed: a space added by the paste, or deleted, is no change.
    pub text: String,
    pub start: usize,
    pub len: usize,
}

/// UTF-16 offsets of each char boundary of `chars`, from `base`.
fn unit_offsets(chars: &[char], base: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(chars.len() + 1);
    let mut at = base;
    out.push(at);
    for c in chars {
        at += c.len_utf16();
        out.push(at);
    }
    out
}

/// Finds `pasted` in `piece`, ending at the caret (`caret` is a char index
/// in the piece), word for word. `None` when it is not there as pasted.
pub fn locate_pasted(piece: Piece<'_>, caret: usize, pasted: &str) -> Option<Anchors> {
    let field: Vec<char> = piece.text.chars().collect();
    let pasted: Vec<char> = pasted.trim().chars().collect();
    if pasted.is_empty() || caret > field.len() {
        return None;
    }
    let end = (0..=MAX_GAP_TO_CARET).find_map(|gap| {
        let end = caret.checked_sub(gap)?;
        let gap_is_space = field[end..caret].iter().all(|c| c.is_whitespace());
        let start = end.checked_sub(pasted.len())?;
        (gap_is_space && field[start..end] == pasted[..]).then_some(end)
    })?;
    let start = end - pasted.len();
    let before_from = start.saturating_sub(ANCHOR_CHARS);
    let after_to = (end + ANCHOR_CHARS).min(field.len());
    let mut before = field[before_from..start].to_vec();
    let mut after = field[end..after_to].to_vec();
    let before_at_edge = piece.at_start && before_from == 0;
    let after_at_edge = piece.at_end && after_to == field.len();
    // The one space on each side that the paste may have added is left out
    // of the anchors, so deleting it does not lose them; it falls between
    // them instead, where spans are trimmed. Never below two characters
    // away from the field's edge, where one character could match inside
    // the paste: then deleting the space ends the watch.
    let shortens = |anchor: &[char], space_at: usize, at_edge: bool| {
        anchor.get(space_at).is_some_and(|c| c.is_whitespace()) && (anchor.len() > 2 || at_edge)
    };
    let mut before_shortened = shortens(&before, before.len().wrapping_sub(1), before_at_edge);
    if before_shortened {
        before.pop();
    }
    let mut after_shortened = shortens(&after, 0, after_at_edge);
    if after_shortened {
        after.remove(0);
    }
    // Only spaces up to the edge (the trailing space Handy adds): the edge
    // itself is the anchor.
    if before_at_edge && before.iter().all(|c| c.is_whitespace()) {
        before.clear();
    }
    if after_at_edge && after.iter().all(|c| c.is_whitespace()) {
        after.clear();
    }
    // An anchor left empty is the field's edge, which nothing can be typed
    // onto.
    before_shortened &= !before.is_empty();
    after_shortened &= !after.is_empty();
    let units = unit_offsets(&field, piece.base);
    Some(Anchors {
        before,
        after,
        before_at_edge,
        after_at_edge,
        last_start: units[start],
        last_len: units[end] - units[start],
        max_span: pasted.len() * 3 + 400,
        before_shortened,
        after_shortened,
        span_first: pasted[0],
        span_last: pasted[pasted.len() - 1],
    })
}

impl Anchors {
    /// The pasted text was the whole field: nothing kept on either side.
    pub fn whole_field(&self) -> bool {
        self.before.is_empty() && self.after.is_empty()
    }

    /// Where the text between the anchors was at the last read, in field
    /// units: start and length.
    pub fn last_place(&self) -> (usize, usize) {
        (self.last_start, self.last_len)
    }

    /// The text between the anchors in a new read, nearest in place and
    /// length to where it was last time. `None` when the anchors are gone:
    /// the field was cleared or sent, or the text around the paste changed.
    pub fn find(&mut self, piece: Piece<'_>) -> Option<Found> {
        let field: Vec<char> = piece.text.chars().collect();
        if piece.at_start && piece.at_end && field.iter().all(|c| c.is_whitespace()) {
            return None;
        }
        let starts: Vec<usize> = if self.before_at_edge {
            if !piece.at_start || !field.starts_with(&self.before) {
                return None;
            }
            vec![self.before.len()]
        } else if self.before.is_empty() {
            // Only at the very start of the field.
            if !piece.at_start {
                return None;
            }
            vec![0]
        } else {
            occurrences(&field, &self.before, 0)
                .into_iter()
                .map(|at| at + self.before.len())
                .collect()
        };
        // With its space left out, an anchor counts only where the span
        // next to it starts (or ends) with a space or with its own first (or
        // last) character as last seen: text typed onto the outside of the
        // anchor ("Jeff" to "Jeff," or "Jeffrey") is never taken into it.
        let joins = |c: char, edge: char| c.is_whitespace() || c == edge;
        let units = unit_offsets(&field, piece.base);
        let mut best: Option<(usize, usize, usize)> = None;
        for start in starts {
            let ends: Vec<usize> = if self.after_at_edge || self.after.is_empty() {
                if !piece.at_end
                    || !field.ends_with(&self.after)
                    || field.len() - self.after.len() < start
                {
                    continue;
                }
                vec![field.len() - self.after.len()]
            } else {
                occurrences(&field, &self.after, start)
            };
            for end in ends {
                if end - start > self.max_span {
                    break;
                }
                if end > start
                    && ((self.before_shortened && !joins(field[start], self.span_first))
                        || (self.after_shortened && !joins(field[end - 1], self.span_last)))
                {
                    continue;
                }
                let (at, len) = (units[start], units[end] - units[start]);
                let cost = at.abs_diff(self.last_start) + len.abs_diff(self.last_len);
                if best.is_none_or(|(c, _, _)| cost < c) {
                    best = Some((cost, start, end));
                }
            }
        }
        let (_, mut start, mut end) = best?;
        // Spaces at the span's ends are no part of it (see `locate_pasted`).
        while start < end && field[start].is_whitespace() {
            start += 1;
        }
        while end > start && field[end - 1].is_whitespace() {
            end -= 1;
        }
        self.last_start = units[start];
        self.last_len = units[end] - units[start];
        if end > start {
            self.span_first = field[start];
            self.span_last = field[end - 1];
        }
        Some(Found {
            text: field[start..end].iter().collect(),
            start: self.last_start,
            len: self.last_len,
        })
    }
}

/// Every index at or after `from` where `needle` starts in `hay`.
fn occurrences(hay: &[char], needle: &[char], from: usize) -> Vec<usize> {
    if needle.is_empty() || hay.len() < needle.len() || from > hay.len() - needle.len() {
        return Vec::new();
    }
    (from..=hay.len() - needle.len())
        .filter(|&i| hay[i..i + needle.len()] == *needle)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caret_after(field: &str, text: &str) -> usize {
        let byte = field.find(text).unwrap() + text.len();
        field[..byte].chars().count()
    }

    #[test]
    fn finds_the_paste_ending_at_the_caret() {
        let field = "Notes: Can you ask Jeff about it? More below.";
        let pasted = "Can you ask Jeff about it?";
        let mut a = locate_pasted(Piece::whole(field), caret_after(field, pasted), pasted).unwrap();
        assert_eq!(
            a.find(Piece::whole(field)).map(|f| f.text).as_deref(),
            Some(pasted)
        );
    }

    #[test]
    fn allows_the_trailing_space_and_refuses_reformatted_text() {
        let field = "Can you ask Jeff about it? ";
        let end = field.chars().count();
        assert!(locate_pasted(Piece::whole(field), end, "Can you ask Jeff about it?").is_some());
        assert!(locate_pasted(Piece::whole(field), end, "can you ask jeff about it").is_none());
        // Not at the caret.
        assert!(locate_pasted(Piece::whole(field), 3, "Can you ask Jeff about it?").is_none());
    }

    #[test]
    fn follows_edits_inside_the_span() {
        let field = "Hi team. Can you ask Jeff about it? Thanks";
        let pasted = "Can you ask Jeff about it?";
        let mut a = locate_pasted(Piece::whole(field), caret_after(field, pasted), pasted).unwrap();
        assert_eq!(
            a.find(Piece::whole("Hi team. Can you ask Jev about it? Thanks"))
                .map(|f| f.text)
                .as_deref(),
            Some("Can you ask Jev about it?")
        );
    }

    #[test]
    fn text_typed_before_and_after_moves_but_keeps_the_span() {
        let head = "Hello everyone on the team, a quick question here. ";
        let tail = " Thanks, and let me know if anything is unclear.";
        let field = format!("{head}Can you ask Jeff about it?{tail}");
        let pasted = "Can you ask Jeff about it?";
        let mut a =
            locate_pasted(Piece::whole(&field), caret_after(&field, pasted), pasted).unwrap();
        let edited = format!("Oh. {head}Can you ask Jev about it?{tail} Bye");
        assert_eq!(
            a.find(Piece::whole(&edited)).map(|f| f.text).as_deref(),
            Some("Can you ask Jev about it?")
        );
    }

    #[test]
    fn an_anchor_at_the_field_edge_is_matched_only_there() {
        let field = "Hi team. Can you ask Jeff about it?";
        let pasted = "Can you ask Jeff about it?";
        let mut a = locate_pasted(Piece::whole(field), field.chars().count(), pasted).unwrap();
        assert_eq!(
            a.find(Piece::whole("Oh. Hi team. Can you ask Jev about it?")),
            None
        );
    }

    #[test]
    fn a_paste_at_the_end_takes_appended_text_with_it() {
        let field = "Hi team. Can you ask Jeff about it?";
        let pasted = "Can you ask Jeff about it?";
        let mut a = locate_pasted(Piece::whole(field), field.chars().count(), pasted).unwrap();
        assert_eq!(
            a.find(Piece::whole("Hi team. Can you ask Jev about it? And soon."))
                .map(|f| f.text)
                .as_deref(),
            Some("Can you ask Jev about it? And soon.")
        );
    }

    #[test]
    fn a_paste_that_is_the_whole_field() {
        let field = "Can you ask Jeff about it?";
        let mut a = locate_pasted(Piece::whole(field), field.chars().count(), field).unwrap();
        assert_eq!(
            a.find(Piece::whole("So can you ask Jev about it?"))
                .map(|f| f.text)
                .as_deref(),
            Some("So can you ask Jev about it?")
        );
        // Sent or cleared.
        assert_eq!(a.find(Piece::whole("")), None);
        assert_eq!(a.find(Piece::whole("  ")), None);
    }

    #[test]
    fn a_cleared_field_or_lost_anchor_ends_it() {
        let field = "Hi team. Can you ask Jeff about it? Thanks";
        let pasted = "Can you ask Jeff about it?";
        let mut a = locate_pasted(Piece::whole(field), caret_after(field, pasted), pasted).unwrap();
        assert_eq!(a.find(Piece::whole("")), None);
        assert_eq!(a.find(Piece::whole("Something else entirely")), None);
    }

    #[test]
    fn repeated_phrases_follow_the_one_pasted() {
        let field = "ok. send it. ok. send it. ok.";
        // The second "send it" was pasted.
        let caret = "ok. send it. ok. send it".chars().count();
        let mut a = locate_pasted(Piece::whole(field), caret, "send it").unwrap();
        assert_eq!(
            a.find(Piece::whole("ok. send it. ok. sent it. ok."))
                .map(|f| f.text)
                .as_deref(),
            Some("sent it")
        );

        // Anchors that repeat too: the occurrence nearest the paste wins.
        let unit = "hello there friend, ".repeat(3);
        let field = format!("{unit}X{unit}X{unit}");
        let caret = unit.chars().count() * 2 + 2;
        let mut a = locate_pasted(Piece::whole(&field), caret, "X").unwrap();
        let edited = format!("{unit}X{unit}Y{unit}");
        assert_eq!(
            a.find(Piece::whole(&edited)).map(|f| f.text).as_deref(),
            Some("Y")
        );
    }

    #[test]
    fn a_trailing_space_at_the_field_end_is_not_an_anchor() {
        // Append Trailing Space on, the paste at the end of the field.
        let field = "Notes: Can you ask Jeff about it? ";
        let pasted = "Can you ask Jeff about it?";
        let mut a = locate_pasted(Piece::whole(field), field.chars().count(), pasted).unwrap();
        assert_eq!(
            a.find(Piece::whole("Notes: Can you ask Jev about it? "))
                .map(|f| f.text)
                .as_deref(),
            Some("Can you ask Jev about it?")
        );
    }

    #[test]
    fn an_after_anchor_that_also_occurs_inside_the_paste() {
        // The paste is two sentences; the field ends with "." after it.
        let field = "Intro: First one. Ask Jeff now.";
        let pasted = "First one. Ask Jeff now";
        let caret = caret_after(field, pasted);
        let mut a = locate_pasted(Piece::whole(field), caret, pasted).unwrap();
        assert_eq!(
            a.find(Piece::whole("Intro: First one. Ask Jev now."))
                .map(|f| f.text)
                .as_deref(),
            Some("First one. Ask Jev now")
        );
    }

    #[test]
    fn a_before_anchor_that_also_occurs_inside_the_paste() {
        let field = "Hi Hi there Jeff and Hi again";
        let pasted = "Hi there Jeff and Hi again";
        let mut a = locate_pasted(Piece::whole(field), field.chars().count(), pasted).unwrap();
        assert_eq!(
            a.find(Piece::whole("Hi Hi there Jev and Hi again"))
                .map(|f| f.text)
                .as_deref(),
            Some("Hi there Jev and Hi again")
        );
    }

    /// A field holding "Hi Jeff" and, after the space the paste added,
    /// `PASTED`, with the caret at the end.
    fn after_hi_jeff() -> Anchors {
        let field = "Hi Jeff Can you send it?";
        locate_pasted(
            Piece::whole(field),
            field.chars().count(),
            "Can you send it?",
        )
        .unwrap()
    }

    #[test]
    fn typing_onto_the_text_before_the_paste_is_not_the_paste() {
        let mut a = after_hi_jeff();
        assert_eq!(a.find(Piece::whole("Hi Jeff, Can you send it?")), None);
        let mut a = after_hi_jeff();
        assert_eq!(a.find(Piece::whole("Hi Jeffrey Can you send it?")), None);
        // Deleting the added space still finds it.
        let mut a = after_hi_jeff();
        assert_eq!(
            a.find(Piece::whole("Hi JeffCan you send it?"))
                .map(|f| f.text)
                .as_deref(),
            Some("Can you send it?")
        );
    }

    #[test]
    fn typing_onto_the_text_after_the_paste_is_not_the_paste() {
        let field = "Can you send it? Thanks Jeff";
        let caret = caret_after(field, "it? ");
        let mut a = locate_pasted(Piece::whole(field), caret, "Can you send it?").unwrap();
        assert_eq!(a.find(Piece::whole("Can you send it? (Thanks Jeff")), None);
        let mut a = locate_pasted(Piece::whole(field), caret, "Can you send it?").unwrap();
        assert_eq!(
            a.find(Piece::whole("Can you send it?Thanks Jeff"))
                .map(|f| f.text)
                .as_deref(),
            Some("Can you send it?")
        );
    }

    #[test]
    fn an_anchor_is_never_shortened_below_two_characters() {
        // Read from unit 100 on: " z" is all there is after the paste, so
        // the space stays in the anchor (a lone letter could match inside
        // the paste).
        let window = "x Can you send it? z";
        let piece = Piece {
            text: window,
            base: 100,
            at_start: false,
            at_end: false,
        };
        let mut a = locate_pasted(piece, caret_after(window, "it? "), "Can you send it?").unwrap();
        assert_eq!(
            a.find(piece).map(|f| f.text).as_deref(),
            Some("Can you send it?")
        );
        // Deleting that space ends the watch instead.
        let edited = Piece {
            text: "x Can you send it?z",
            ..piece
        };
        assert_eq!(a.find(edited), None);
    }

    #[test]
    fn a_part_of_a_long_field_is_followed_by_its_units() {
        // Only a window of the field is read, starting at unit 1000.
        let window = "xx. Can you ask Jeff about it? yy";
        let piece = Piece {
            text: window,
            base: 1000,
            at_start: false,
            at_end: false,
        };
        let mut a = locate_pasted(
            piece,
            caret_after(window, "about it?"),
            "Can you ask Jeff about it?",
        )
        .unwrap();
        assert_eq!(a.last_place(), (1004, 26));
        // Text typed before the window moved it on by 5 units.
        let moved = "ello xx. Can you ask Jev about it? yy";
        let piece = Piece {
            text: moved,
            base: 1000,
            at_start: false,
            at_end: false,
        };
        let found = a.find(piece).unwrap();
        assert_eq!(
            (found.text.as_str(), found.start, found.len),
            ("Can you ask Jev about it?", 1009, 25)
        );
    }
}
