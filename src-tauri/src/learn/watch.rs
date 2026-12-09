//! The watch on the field a dictation was pasted into: when to read it, when
//! to stop, and which version of the edited text to judge. The reading
//! itself sits behind [`FieldReader`] (Accessibility on macOS); time behind
//! [`WatchClock`], so the loop is tested without either.

use std::time::Duration;

use super::edit::{shape, Shape};
use super::span::{locate_pasted, Piece};

/// One read of the watched field, and which part of it to read.
pub use crate::context::collector::{FieldRead as Read, FieldWant as Want};

/// Reads the field focused at the first read, every later read checking it
/// still has focus.
pub trait FieldReader {
    fn read(&mut self, want: Want) -> Read;
}

pub trait WatchClock {
    /// Time since the watch began.
    fn elapsed(&self) -> Duration;
    fn sleep(&self, duration: Duration);
}

/// How the watch runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatchLimits {
    /// From the paste to the first read.
    pub first_read: Duration,
    pub interval: Duration,
    /// The interval once reads have been slow ([`Self::backoff_after`]).
    pub slow_interval: Duration,
    /// How long a version must stay unchanged to count as finished typing.
    pub settle: Duration,
    /// From the paste to the end of the watch.
    pub max: Duration,
    /// Slow reads in a row (out of time) that end the watch.
    pub max_slow_reads: u32,
    /// A read longer than this counts towards backing off.
    pub backoff_read: Duration,
    /// Reads over [`Self::backoff_read`] after which the interval becomes
    /// [`Self::slow_interval`].
    pub backoff_after: u32,
    /// A read longer than this counts towards ending the watch.
    pub too_slow_read: Duration,
    /// Reads over [`Self::too_slow_read`] that end the watch.
    pub too_slow_reads: u32,
}

impl Default for WatchLimits {
    fn default() -> Self {
        Self {
            first_read: Duration::from_millis(300),
            interval: Duration::from_millis(500),
            slow_interval: Duration::from_secs(1),
            settle: Duration::from_secs(1),
            max: Duration::from_secs(90),
            max_slow_reads: 3,
            backoff_read: Duration::from_millis(30),
            backoff_after: 2,
            too_slow_read: Duration::from_millis(100),
            too_slow_reads: 3,
        }
    }
}

/// Why a watch ended. Logged as is: it carries no text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchEnd {
    /// The first read found no readable field, or a refusal rule applied.
    NotReadable,
    /// The pasted text was not in the field word for word at the caret.
    NotFound,
    FocusLeft,
    /// The text around the paste is gone: sent, cleared or rewritten around.
    AnchorsGone,
    TimeUp,
    NewDictation,
    /// A refusal rule began to apply during the watch.
    Refused,
    SlowReads,
    /// The setting was turned off or the app excluded during the watch.
    TurnedOff,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatchResult {
    pub end: WatchEnd,
    /// The text in the paste's place to judge, if the watch got that far.
    /// After a rewrite, the last version that stayed put before it, handed
    /// to [`WatchChecks::on_rewrite`] at that moment: a rewrite teaches no
    /// word, and nothing seen after it changes what is judged.
    pub judged: Option<String>,
    /// The pasted text was rewritten during the watch.
    pub rewritten: bool,
    /// The text in the paste's place when the watch ended, chosen by the
    /// same rule as `judged` but followed through a rewrite: what is saved
    /// as the user's edit. Once a read finds the span empty (a chat box
    /// sent), the version before that, and nothing typed later. `None`
    /// where nothing is judged, and after a refusal.
    pub observed: Option<String>,
    /// The paste was the whole field: both anchors are the field's edges.
    pub whole_field: bool,
}

/// What the watch asks of the app between reads.
pub struct WatchChecks<'a> {
    /// Another dictation has started since.
    pub new_dictation: &'a dyn Fn() -> bool,
    /// The setting is still on and the app not excluded.
    pub allowed: &'a dyn Fn() -> bool,
    /// Called once, at a rewrite, with the version to judge, so judging
    /// starts then while the watch follows the span for the saved edit.
    pub on_rewrite: &'a dyn Fn(&str),
}

/// Watches the field the paste of `pasted` went into, until one of the
/// ends in [`WatchEnd`].
pub fn run_watch(
    reader: &mut dyn FieldReader,
    clock: &dyn WatchClock,
    checks: WatchChecks<'_>,
    pasted: &str,
    limits: WatchLimits,
) -> WatchResult {
    let ended = |end, judged| WatchResult {
        end,
        judged,
        rewritten: false,
        observed: None,
        whole_field: false,
    };
    clock.sleep(limits.first_read);
    if (checks.new_dictation)() {
        return ended(WatchEnd::NewDictation, None);
    }
    if !(checks.allowed)() {
        return ended(WatchEnd::TurnedOff, None);
    }
    let pasted_units = pasted.trim().encode_utf16().count();
    let Read::Text {
        text,
        base,
        at_start,
        at_end,
        caret,
    } = reader.read(Want::BeforeCaret(pasted_units))
    else {
        return ended(WatchEnd::NotReadable, None);
    };
    let Some(caret) = caret else {
        return ended(WatchEnd::NotReadable, None);
    };
    let piece = Piece {
        text: &text,
        base,
        at_start,
        at_end,
    };
    let Some(mut anchors) = locate_pasted(piece, caret, pasted) else {
        return ended(WatchEnd::NotFound, None);
    };
    drop(text);

    // The versions to judge, until a rewrite; then what was judged at it.
    // The versions seen, followed through a rewrite, until the span is
    // first found empty; then what was seen before it.
    let mut judging = Versions::new(pasted.trim(), clock.elapsed());
    let mut judged_at_rewrite: Option<String> = None;
    let mut seen = judging.clone();
    let mut seen_before_empty: Option<String> = None;
    let mut last_span = pasted.trim().to_string();
    let mut slow = 0;
    let (mut over_backoff, mut over_limit) = (0, 0);
    let end = loop {
        if clock.elapsed() >= limits.max {
            break WatchEnd::TimeUp;
        }
        clock.sleep(if over_backoff >= limits.backoff_after {
            limits.slow_interval
        } else {
            limits.interval
        });
        if (checks.new_dictation)() {
            break WatchEnd::NewDictation;
        }
        if !(checks.allowed)() {
            break WatchEnd::TurnedOff;
        }
        let (start, len) = anchors.last_place();
        let began = clock.elapsed();
        let read = reader.read(Want::Span { start, len });
        let took = clock.elapsed().saturating_sub(began);
        if took > limits.backoff_read {
            over_backoff += 1;
        }
        if took > limits.too_slow_read {
            over_limit += 1;
            if over_limit >= limits.too_slow_reads {
                break WatchEnd::SlowReads;
            }
        }
        let span = match read {
            Read::Text {
                text,
                base,
                at_start,
                at_end,
                ..
            } => {
                let piece = Piece {
                    text: &text,
                    base,
                    at_start,
                    at_end,
                };
                match anchors.find(piece) {
                    Some(found) => found.text,
                    None => break WatchEnd::AnchorsGone,
                }
            }
            Read::Unchanged => last_span.clone(),
            Read::FocusLost => break WatchEnd::FocusLeft,
            Read::Refused => break WatchEnd::Refused,
            Read::Slow => {
                slow += 1;
                if slow >= limits.max_slow_reads {
                    break WatchEnd::SlowReads;
                }
                continue;
            }
        };
        slow = 0;
        let now = clock.elapsed();
        // A rewrite ends the judging, as the watch used to end: the last
        // version that stayed put is judged now. The watch goes on only for
        // the saved edit.
        if judged_at_rewrite.is_none() {
            if shape(pasted, &span) == Shape::Rewrite {
                let judged = judging.settled.clone();
                (checks.on_rewrite)(&judged);
                judged_at_rewrite = Some(judged);
            } else {
                judging.see(&span, now, limits.settle);
            }
        }
        if seen_before_empty.is_none() {
            if span.trim().is_empty() {
                // Sent, or deleted: what is typed next is another message.
                seen_before_empty = Some(seen.clone().finished(WatchEnd::AnchorsGone));
            } else {
                seen.see(&span, now, limits.settle);
            }
        }
        last_span = span;
    };
    let rewritten = judged_at_rewrite.is_some();
    if end == WatchEnd::TurnedOff {
        return WatchResult {
            rewritten,
            ..ended(end, None)
        };
    }
    let observed = match seen_before_empty {
        Some(before) => before,
        None => seen.finished(end),
    };
    WatchResult {
        end,
        judged: Some(judged_at_rewrite.unwrap_or_else(|| judging.finished(end))),
        rewritten,
        observed: (end != WatchEnd::Refused).then_some(observed),
        whole_field: anchors.whole_field(),
    }
}

/// The versions of the span over a watch: the latest, when it appeared and
/// on how many reads; and the last one that stayed put (the paste itself to
/// begin with).
#[derive(Clone)]
struct Versions {
    latest: String,
    latest_since: Duration,
    latest_reads: u32,
    settled: String,
}

impl Versions {
    fn new(pasted: &str, now: Duration) -> Self {
        Self {
            latest: pasted.to_string(),
            latest_since: now,
            latest_reads: 1,
            settled: pasted.to_string(),
        }
    }

    fn see(&mut self, span: &str, now: Duration, settle: Duration) {
        if span != self.latest {
            self.latest = span.to_string();
            self.latest_since = now;
            self.latest_reads = 1;
        } else {
            self.latest_reads += 1;
            if now.saturating_sub(self.latest_since) >= settle {
                self.settled = self.latest.clone();
            }
        }
    }

    /// The version the watch ends on. When the user finished with the field,
    /// the last version seen is what they meant, if it was seen on two reads
    /// (one read may have caught a word half typed). Otherwise the last one
    /// that stayed put.
    fn finished(self, end: WatchEnd) -> String {
        match end {
            WatchEnd::FocusLeft | WatchEnd::AnchorsGone | WatchEnd::NewDictation
                if self.latest_reads >= 2 =>
            {
                self.latest
            }
            _ => self.settled,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;

    struct Script(VecDeque<Read>);

    impl FieldReader for Script {
        fn read(&mut self, _want: Want) -> Read {
            self.0.pop_front().unwrap_or(Read::FocusLost)
        }
    }

    #[derive(Default)]
    struct FakeClock(Cell<Duration>);

    impl WatchClock for FakeClock {
        fn elapsed(&self) -> Duration {
            self.0.get()
        }
        fn sleep(&self, d: Duration) {
            self.0.set(self.0.get() + d);
        }
    }

    const PASTED: &str = "Can you ask Jeff about it?";

    fn text(s: &str) -> Read {
        Read::Text {
            text: s.to_string(),
            base: 0,
            at_start: true,
            at_end: true,
            caret: Some(s.chars().count()),
        }
    }

    fn checks<'a>(new_dictation: &'a dyn Fn() -> bool) -> WatchChecks<'a> {
        WatchChecks {
            new_dictation,
            allowed: &|| true,
            on_rewrite: &|_| {},
        }
    }

    fn watch(reads: Vec<Read>) -> WatchResult {
        let mut reader = Script(reads.into());
        run_watch(
            &mut reader,
            &FakeClock::default(),
            checks(&|| false),
            PASTED,
            WatchLimits::default(),
        )
    }

    #[test]
    fn an_unreadable_field_ends_it_silently() {
        assert_eq!(watch(vec![Read::Refused]).end, WatchEnd::NotReadable);
        assert_eq!(
            watch(vec![Read::Text {
                text: PASTED.into(),
                base: 0,
                at_start: true,
                at_end: true,
                caret: None
            }])
            .end,
            WatchEnd::NotReadable
        );
        assert_eq!(
            watch(vec![text("can you ask jeff about it")]).end,
            WatchEnd::NotFound
        );
    }

    /// A read of `s` with the caret after the first `at`.
    fn text_with_caret(s: &str, at: &str) -> Read {
        let byte = s.find(at).unwrap() + at.len();
        Read::Text {
            text: s.to_string(),
            base: 0,
            at_start: true,
            at_end: true,
            caret: Some(s[..byte].chars().count()),
        }
    }

    #[test]
    fn deleting_the_added_leading_space_then_fixing_a_word_is_seen() {
        // Pasted with a space added before it, after "Notes.".
        let r = watch(vec![
            text("Notes. Can you ask Jeff about it?"),
            text("Notes.Can you ask Jeff about it?"),
            text("Notes.Can you ask Jeff about it?"),
            text("Notes.Can you ask Jev about it?"),
            text("Notes.Can you ask Jev about it?"),
        ]);
        assert_eq!(r.end, WatchEnd::FocusLeft);
        assert_eq!(r.judged.as_deref(), Some("Can you ask Jev about it?"));
        assert_eq!(r.observed.as_deref(), Some("Can you ask Jev about it?"));
    }

    #[test]
    fn the_added_spaces_deleted_or_typed_next_to_are_no_edit() {
        // Pasted mid-field with a space added on each side.
        let field = "Notes. Can you ask Jeff about it? Then more";
        let r = watch(vec![
            text_with_caret(field, "it? "),
            text("Notes.Can you ask Jeff about it? Then more"),
            text("Notes.Can you ask Jeff about it?Then more"),
            text("Notes.Can you ask Jeff about it?Then more"),
            text("Notes. Can you ask Jeff about it?  Then more"),
            text("Notes. Can you ask Jeff about it?  Then more"),
        ]);
        assert_eq!(r.end, WatchEnd::FocusLeft);
        assert_eq!(r.judged.as_deref(), Some(PASTED));
        assert_eq!(r.observed.as_deref(), Some(PASTED));
    }

    #[test]
    fn editing_the_word_before_the_added_space_saves_nothing() {
        for edited in [
            "Hi Jeff, Can you ask Jeff about it?",
            "Hi Jeffrey Can you ask Jeff about it?",
        ] {
            let r = watch(vec![
                text("Hi Jeff Can you ask Jeff about it?"),
                text(edited),
                text(edited),
            ]);
            assert_eq!(r.end, WatchEnd::AnchorsGone, "{edited}");
            assert_eq!(r.judged.as_deref(), Some(PASTED), "{edited}");
            assert_eq!(r.observed.as_deref(), Some(PASTED), "{edited}");
        }
    }

    #[test]
    fn a_fix_then_sending_judges_the_fix() {
        let r = watch(vec![
            text(PASTED),
            text("Can you ask Je about it?"),
            text("Can you ask Jev about it?"),
            text("Can you ask Jev about it?"),
            text(""),
        ]);
        assert_eq!(r.end, WatchEnd::AnchorsGone);
        assert_eq!(r.judged.as_deref(), Some("Can you ask Jev about it?"));
    }

    #[test]
    fn a_version_seen_once_before_sending_is_not_judged() {
        // Caught mid-word, then sent.
        let r = watch(vec![
            text(PASTED),
            text("Can you ask Jeffr about it?"),
            text(""),
        ]);
        assert_eq!(r.end, WatchEnd::AnchorsGone);
        assert_eq!(r.judged.as_deref(), Some(PASTED));
    }

    #[test]
    fn leaving_the_field_judges_the_last_version() {
        let r = watch(vec![
            text(PASTED),
            text("Can you ask Jev about it?"),
            text("Can you ask Jev about it?"),
        ]);
        assert_eq!(r.end, WatchEnd::FocusLeft);
        assert_eq!(r.judged.as_deref(), Some("Can you ask Jev about it?"));
    }

    #[test]
    fn time_up_judges_the_last_version_that_stayed() {
        let mut reads = vec![text(PASTED)];
        reads.extend(vec![text("Can you ask Jev about it?"); 4]);
        // Still typing when time runs out.
        reads.extend((0..400).map(|i| {
            text(&format!(
                "Can you ask Jev{} about it?",
                "x".repeat(i % 3 + 1)
            ))
        }));
        let mut reader = Script(reads.into());
        let r = run_watch(
            &mut reader,
            &FakeClock::default(),
            checks(&|| false),
            PASTED,
            WatchLimits::default(),
        );
        assert_eq!(r.end, WatchEnd::TimeUp);
        assert_eq!(r.judged.as_deref(), Some("Can you ask Jev about it?"));
    }

    #[test]
    fn a_new_dictation_ends_it() {
        let reads = RefCell::new(0);
        let mut reader = Script(
            vec![
                text(PASTED),
                text("Can you ask Jev about it?"),
                text("Can you ask Jev about it?"),
            ]
            .into(),
        );
        let r = run_watch(
            &mut reader,
            &FakeClock::default(),
            checks(&|| {
                *reads.borrow_mut() += 1;
                *reads.borrow() > 3
            }),
            PASTED,
            WatchLimits::default(),
        );
        assert_eq!(r.end, WatchEnd::NewDictation);
        assert_eq!(r.judged.as_deref(), Some("Can you ask Jev about it?"));
    }

    #[test]
    fn a_rewrite_is_judged_by_the_version_before_and_observed_to_the_end() {
        let r = watch(vec![
            text(PASTED),
            text("Can you ask Jev about it?"),
            text("Can you ask Jev about it?"),
            text("Can you ask Jev about it?"),
            text("Totally"),
            text("Totally different words now here"),
            text("Totally different words now here"),
        ]);
        assert_eq!(r.end, WatchEnd::FocusLeft);
        assert!(r.rewritten);
        assert_eq!(r.judged.as_deref(), Some("Can you ask Jev about it?"));
        assert_eq!(
            r.observed.as_deref(),
            Some("Totally different words now here")
        );
    }

    #[test]
    fn a_fix_seen_twice_then_rewritten_is_judged_as_before_whatever_the_end() {
        let jev = "Can you ask Jev about it?";
        let rewrite = "Totally different words now here";
        let reads = || {
            vec![
                text(PASTED),
                text(jev),
                text(jev),
                text(rewrite),
                text(rewrite),
            ]
        };
        let run = |reads: Vec<Read>, new_after: Option<usize>| {
            let calls = RefCell::new(Vec::new());
            let polls = Cell::new(0);
            let new_dictation = || {
                polls.set(polls.get() + 1);
                new_after.is_some_and(|n| polls.get() > n)
            };
            let on_rewrite = |judged: &str| calls.borrow_mut().push(judged.to_string());
            let r = run_watch(
                &mut Script(reads.into()),
                &FakeClock::default(),
                WatchChecks {
                    new_dictation: &new_dictation,
                    allowed: &|| true,
                    on_rewrite: &on_rewrite,
                },
                PASTED,
                WatchLimits::default(),
            );
            (r, calls.into_inner())
        };
        let mut sent = reads();
        sent.push(text(""));
        for (r, calls) in [run(reads(), None), run(sent, None), run(reads(), Some(5))] {
            // Jev was never settled: the paste is judged, at the rewrite.
            assert_eq!(r.judged.as_deref(), Some(PASTED), "{:?}", r.end);
            assert_eq!(calls, [PASTED]);
            assert!(r.rewritten);
            assert_eq!(r.observed.as_deref(), Some(rewrite), "{:?}", r.end);
        }
        let ends: Vec<WatchEnd> = [run(reads(), None), run(reads(), Some(5))]
            .into_iter()
            .map(|(r, _)| r.end)
            .collect();
        assert_eq!(ends, [WatchEnd::FocusLeft, WatchEnd::NewDictation]);
    }

    #[test]
    fn nothing_typed_after_the_span_empties_is_observed() {
        // A paste after some text; the user deletes it, then types on.
        let head = "Hi team, a quick one. ";
        let piece = |s: &str| text(&format!("{head}{s}"));
        let jev = "Can you ask Jev about it?";
        let r = run_watch(
            &mut Script(
                vec![
                    piece(PASTED),
                    piece(jev),
                    piece(jev),
                    piece(""),
                    piece("Next one is about the deploy plan"),
                    piece("Next one is about the deploy plan"),
                ]
                .into(),
            ),
            &FakeClock::default(),
            checks(&|| false),
            PASTED,
            WatchLimits::default(),
        );
        assert!(!r.whole_field);
        assert_eq!(r.observed.as_deref(), Some(jev));

        // A whole-field chat box cleared on send: the watch ends there.
        let r = watch(vec![
            text(PASTED),
            text(""),
            text("Next one is about the deploy plan"),
        ]);
        assert_eq!(r.end, WatchEnd::AnchorsGone);
        assert_eq!(r.observed.as_deref(), Some(PASTED));
    }

    #[test]
    fn a_whole_field_paste_is_followed_through_a_retype() {
        let r = watch(vec![
            text(PASTED),
            text("Next one is about the deploy plan"),
            text("Next one is about the deploy plan"),
            text(""),
        ]);
        assert!(r.whole_field && r.rewritten);
        assert_eq!(
            r.observed.as_deref(),
            Some("Next one is about the deploy plan")
        );
    }

    #[test]
    fn a_later_edit_in_the_same_watch_is_the_one_observed() {
        let r = watch(vec![
            text(PASTED),
            text("Can you ask Jev about it?"),
            text("Can you ask Jev about it?"),
            text("Can you ask Jev about this?"),
            text("Can you ask Jev about this?"),
            text(""),
        ]);
        assert_eq!(r.end, WatchEnd::AnchorsGone);
        assert_eq!(r.observed.as_deref(), Some("Can you ask Jev about this?"));
        assert_eq!(r.observed, r.judged);
    }

    #[test]
    fn a_version_seen_once_is_not_observed() {
        let r = watch(vec![
            text(PASTED),
            text("Can you ask Jeffr about it?"),
            text(""),
        ]);
        assert_eq!(r.observed.as_deref(), Some(PASTED));
    }

    #[test]
    fn nothing_is_observed_when_the_watch_could_not_run_or_was_refused() {
        assert_eq!(watch(vec![Read::Refused]).observed, None);
        assert_eq!(
            watch(vec![text("can you ask jeff about it")]).observed,
            None
        );
        let r = watch(vec![
            text(PASTED),
            text("Can you ask Jev about it?"),
            text("Can you ask Jev about it?"),
            Read::Refused,
        ]);
        assert_eq!(r.end, WatchEnd::Refused);
        assert_eq!(r.observed, None);
    }

    #[test]
    fn slow_reads_in_a_row_end_it() {
        let r = watch(vec![text(PASTED), Read::Slow, Read::Slow, Read::Slow]);
        assert_eq!(r.end, WatchEnd::SlowReads);
        let r = watch(vec![
            text(PASTED),
            Read::Slow,
            Read::Slow,
            text(PASTED),
            Read::Slow,
            Read::FocusLost,
        ]);
        assert_eq!(r.end, WatchEnd::FocusLeft);
    }

    #[test]
    fn an_unchanged_read_counts_as_the_same_version() {
        let r = watch(vec![
            text(PASTED),
            text("Can you ask Jev about it?"),
            Read::Unchanged,
            text(""),
        ]);
        assert_eq!(r.judged.as_deref(), Some("Can you ask Jev about it?"));
    }

    #[test]
    fn turning_the_setting_off_stops_it_without_judging() {
        let mut reader = Script(vec![text(PASTED), text("Can you ask Jev about it?")].into());
        let reads = RefCell::new(0);
        let r = run_watch(
            &mut reader,
            &FakeClock::default(),
            WatchChecks {
                new_dictation: &|| false,
                allowed: &|| {
                    *reads.borrow_mut() += 1;
                    *reads.borrow() < 3
                },
                on_rewrite: &|_| {},
            },
            PASTED,
            WatchLimits::default(),
        );
        assert_eq!(
            r,
            WatchResult {
                end: WatchEnd::TurnedOff,
                judged: None,
                rewritten: false,
                observed: None,
                whole_field: false,
            }
        );
    }

    /// A field whose reads take `took` each, on the shared clock.
    struct Taking<'a> {
        clock: &'a FakeClock,
        took: Duration,
        wants: Vec<Want>,
    }

    impl FieldReader for Taking<'_> {
        fn read(&mut self, want: Want) -> Read {
            self.clock.sleep(self.took);
            self.wants.push(want);
            text(PASTED)
        }
    }

    #[test]
    fn slow_reads_back_off_then_end_it() {
        // 50 ms reads: after two, one read a second.
        let clock = FakeClock::default();
        let mut reader = Taking {
            clock: &clock,
            took: Duration::from_millis(50),
            wants: vec![],
        };
        let limits = WatchLimits {
            max: Duration::from_secs(10),
            ..Default::default()
        };
        let r = run_watch(&mut reader, &clock, checks(&|| false), PASTED, limits);
        assert_eq!(r.end, WatchEnd::TimeUp);
        // 0.3 s, two reads at 0.5 s, then about one a second to 10 s.
        assert!(
            (10..=13).contains(&reader.wants.len()),
            "{}",
            reader.wants.len()
        );
        assert_eq!(reader.wants[0], Want::BeforeCaret(PASTED.len()));
        assert_eq!(
            reader.wants[1],
            Want::Span {
                start: 0,
                len: PASTED.len()
            }
        );

        // 120 ms reads: the third one after the first ends it.
        let clock = FakeClock::default();
        let mut reader = Taking {
            clock: &clock,
            took: Duration::from_millis(120),
            wants: vec![],
        };
        let r = run_watch(
            &mut reader,
            &clock,
            checks(&|| false),
            PASTED,
            WatchLimits::default(),
        );
        assert_eq!(r.end, WatchEnd::SlowReads);
        assert_eq!(reader.wants.len(), 4);
    }
}
