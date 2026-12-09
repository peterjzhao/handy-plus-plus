//! Reads the on-screen context when a dictation starts.
//!
//! The platform code lives in `collector_macos.rs` (macOS Accessibility API);
//! every other platform returns `SkipReason::Unsupported`. This file holds the
//! public entry point and the pure helpers (range arithmetic, UTF-16 slicing,
//! basename extraction, exclusion matching, private-window detection), which
//! are unit-tested on every platform.
//!
//! Parts of the helpers are adapted from Hex (github.com/anomalyco/hex),
//! src/accessibility.rs, MIT licence, Copyright (c) 2026 Christopher Langton.
//! See THIRD_PARTY_NOTICES.md at the repository root.

// The helpers are used only by the macOS collector (and the tests).
#![cfg_attr(not(target_os = "macos"), allow(dead_code))]

use super::types::{CaptureOptions, DictationContext, SkipReason};

#[cfg(target_os = "macos")]
#[path = "collector_macos.rs"]
mod macos;

/// Bundle identifiers that are never read (password managers and the like).
///
/// Verified on this machine: `com.apple.Passwords`, `com.apple.keychainaccess`.
/// The others are the identifiers the vendors ship (both the direct-download
/// and the App Store builds where they differ).
pub const DEFAULT_EXCLUDED_BUNDLE_IDS: &[&str] = &[
    // 1Password 7 and 8
    "com.agilebits.onepassword7",
    "com.agilebits.onepassword-osx",
    "com.1password.1password",
    // Bitwarden
    "com.bitwarden.desktop",
    // LastPass
    "com.lastpass.LastPass",
    "com.lastpass.lastpassmacdesktop",
    // Dashlane
    "com.dashlane.Dashlane",
    "com.dashlane.dashlanephonefinal",
    // KeePassXC
    "org.keepassxc.keepassxc",
    // Enpass
    "in.sinew.Enpass-Desktop",
    "in.sinew.Enpass-Desktop.App",
    // Proton Pass
    "me.proton.pass.electron",
    // Apple Passwords and Keychain Access
    "com.apple.Passwords",
    "com.apple.keychainaccess",
];

/// Handy++'s own bundle identifier: never read.
pub(crate) const OWN_BUNDLE_ID: &str = "com.handyplusplus.app";

/// Takes one snapshot of the frontmost app (or `opts.target_pid`).
///
/// Blocking, and bounded by `opts.deadline`: callers run it on their own
/// thread. Never panics; any failure yields a context with `skipped` set or
/// with whatever was read so far. Never logs captured text, only counts and
/// timings.
pub fn capture(opts: &CaptureOptions) -> DictationContext {
    #[cfg(target_os = "macos")]
    {
        let started = std::time::Instant::now();
        let mut context = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            macos::capture(opts, started)
        }))
        .unwrap_or_else(|_| {
            log::warn!("context capture panicked; returning an empty context");
            DictationContext::skipped(SkipReason::Timeout)
        });
        context.capture_ms = started.elapsed().as_millis().min(u32::MAX as u128) as u32;
        log::debug!(
            "context capture: {} ms, skipped={:?}, before={} selected={} after={} visible={} title={} docs={} url={}",
            context.capture_ms,
            context.skipped,
            context.text_before.chars().count(),
            context.selected_text.chars().count(),
            context.text_after.chars().count(),
            context.visible_text.chars().count(),
            context.window_title.as_ref().map_or(0, |t| t.chars().count()),
            context.documents.len(),
            context.url.is_some(),
        );
        context
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = opts;
        DictationContext::skipped(SkipReason::Unsupported)
    }
}

/// Pays the one-off costs of the first capture ahead of time: loading the
/// app lookup (AppKit / LaunchServices) and opening the first Accessibility
/// connection. Reads no text from any app: it asks only for the frontmost
/// app's identity and for `AXRole` (a fixed role name) of the system-wide
/// element and of the frontmost app's application element, skipping this
/// process and excluded apps.
///
/// Blocking for a few tens of milliseconds the first time; call it from a
/// background thread at startup. Does nothing when Accessibility is not
/// trusted or on other platforms. Never panics.
pub fn warm_up() {
    #[cfg(target_os = "macos")]
    {
        let started = std::time::Instant::now();
        if std::panic::catch_unwind(macos::warm_up).is_err() {
            log::warn!("context warm-up panicked");
        }
        log::debug!(
            "context capture: warm-up took {} ms",
            started.elapsed().as_millis()
        );
    }
}

/// The text right around the caret of the focused field, read just before
/// a paste so the dictation can be fitted to it (Handy++).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AroundCaret {
    /// Up to `max_before` UTF-16 units before the caret or selection; empty
    /// at the start of the field.
    pub before: String,
    /// Up to `max_after` units after the caret or selection; empty at the
    /// end of the field.
    pub after: String,
}

/// Reads [`AroundCaret`] under the capture's refusals (permission, secure
/// input and fields, excluded apps, private windows, Handy++ itself).
/// `expected` is the app and window title the dictation's capture read at
/// the key press. Blocking, bounded by `deadline`; `None` when the field
/// cannot be read in full by then. Never panics, never logs what it reads.
pub fn read_around_caret(
    excluded: &[String],
    expected: Option<(&str, Option<&str>)>,
    deadline: std::time::Duration,
    max_before: usize,
    max_after: usize,
) -> Option<AroundCaret> {
    #[cfg(target_os = "macos")]
    {
        objc2::rc::autoreleasepool(|_| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                macos::read_around_caret(
                    excluded,
                    expected,
                    deadline,
                    max_before as i64,
                    max_after as i64,
                )
            }))
            .ok()
            .flatten()
            .map(|(before, after)| AroundCaret { before, after })
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (excluded, expected, deadline, max_before, max_after);
        None
    }
}

/// One read of a watched field (see [`FocusedField`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldRead {
    /// Part of its text: `text` starts at UTF-16 unit `base` of the field,
    /// `at_start`/`at_end` say whether it reaches the field's edges, and
    /// `caret` is a char index in `text` when the caret falls inside it.
    Text {
        text: String,
        base: usize,
        at_start: bool,
        at_end: bool,
        caret: Option<usize>,
    },
    /// Length and selection are as at the last read, so the text was not
    /// read again.
    Unchanged,
    /// Focus moved to another element or app.
    FocusLost,
    /// A refusal rule applies (permission, secure input, secure field,
    /// excluded app, private window, Handy++ itself, another app than the
    /// dictation's) or the field has no readable text.
    Refused,
    /// The read failed or ran out of time; worth another try.
    Slow,
}

/// Which part of the field to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldWant {
    /// This many UTF-16 units before the caret (the first read, to find
    /// the paste).
    BeforeCaret(usize),
    /// The span last seen: start and length in UTF-16 units.
    Span { start: usize, len: usize },
}

/// The focused text field in the frontmost app, read under the capture's
/// rules and time limit. The first read binds the element; each later read
/// first checks that it still has focus. Only the wanted part plus a margin
/// is read, never the whole value. Must stay on the thread that made it.
/// Never logs what it reads.
pub struct FocusedField {
    #[cfg(target_os = "macos")]
    inner: macos::FieldWatch,
}

impl FocusedField {
    /// `excluded`: the user's excluded apps. `expected_bundle`: the app the
    /// dictation's own capture read; any other app is refused.
    pub fn new(excluded: Vec<String>, expected_bundle: Option<String>) -> Self {
        #[cfg(target_os = "macos")]
        {
            Self {
                inner: macos::FieldWatch::new(excluded, expected_bundle),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (excluded, expected_bundle);
            Self {}
        }
    }

    /// Reads the field, inside its own autorelease pool. Bounded by the
    /// capture's deadline; never panics.
    pub fn read(&mut self, want: FieldWant) -> FieldRead {
        #[cfg(target_os = "macos")]
        {
            objc2::rc::autoreleasepool(|_| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.inner.read(want)))
                    .unwrap_or(FieldRead::Refused)
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = want;
            FieldRead::Refused
        }
    }
}

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

/// Whether `bundle_id` is on the built-in list or the user's list.
/// Case-insensitive, exact match.
pub(crate) fn is_excluded_bundle(bundle_id: &str, extra: &[String]) -> bool {
    let id = bundle_id.trim();
    if id.is_empty() {
        return false;
    }
    DEFAULT_EXCLUDED_BUNDLE_IDS
        .iter()
        .any(|e| e.eq_ignore_ascii_case(id))
        || extra.iter().any(|e| e.trim().eq_ignore_ascii_case(id))
}

/// Browser bundle identifiers. A browser's window must be positively known
/// to be a normal window before anything is read from it (see
/// `is_private_marker`). A trailing `.` entry matches every channel
/// (`com.google.Chrome.beta`, `.dev`, `.canary`).
const BROWSER_BUNDLE_IDS: &[&str] = &[
    "com.apple.Safari",
    "com.apple.SafariTechnologyPreview",
    "com.google.Chrome",
    "com.google.Chrome.",
    "org.chromium.Chromium",
    "com.brave.Browser",
    "com.brave.Browser.",
    "com.microsoft.edgemac",
    "com.microsoft.edgemac.",
    "company.thebrowser.Browser",
    "company.thebrowser.dia",
    "org.mozilla.firefox",
    "org.mozilla.firefoxdeveloperedition",
    "org.mozilla.nightly",
    "app.zen-browser.zen",
    "com.vivaldi.Vivaldi",
    "com.operasoftware.Opera",
    "com.operasoftware.Opera.",
    "com.operasoftware.OperaGX",
    "com.kagi.kagimacOS",
    "com.duckduckgo.macos.browser",
    "com.duckduckgo.macos.browser.",
];

/// Whether `bundle_id` is a web browser (case-insensitive).
pub(crate) fn is_browser_bundle(bundle_id: &str) -> bool {
    let id = bundle_id.trim().to_ascii_lowercase();
    !id.is_empty()
        && BROWSER_BUNDLE_IDS.iter().any(|entry| {
            let entry = entry.to_ascii_lowercase();
            if entry.ends_with('.') {
                id.starts_with(&entry)
            } else {
                id == entry
            }
        })
}

/// Private-window markers, lower-cased.
///
/// Verified against the browsers' own localisation files on macOS:
/// - Chrome (locale.pak): "Incognito" (en), "无痕" (zh-CN), "無痕" (zh-TW).
/// - Safari (Safari.framework strings, "Private Browsing (window title)" and
///   "%@, Private Browsing"): "Private Browsing" (en), "无痕浏览" (zh-CN),
///   "私密瀏覽" (zh-TW, zh-HK).
///
/// Not verified (no local install): Edge "InPrivate" (a brand name, not
/// translated), Firefox "Private Browsing" / "隐私浏览" / "隱私瀏覽", Brave
/// "Private".
const PRIVATE_MARKERS: &[&str] = &[
    "incognito",
    "private browsing",
    "inprivate",
    "private window",
    "(private)",
    "无痕",
    "無痕",
    "私密瀏覽",
    "私密浏览",
    "隐私浏览",
    "隱私瀏覽",
];

/// Whether a string (a window title, a toolbar label) marks a private
/// browsing window.
pub(crate) fn is_private_marker(text: &str) -> bool {
    let lower = text.to_lowercase();
    PRIVATE_MARKERS.iter().any(|marker| lower.contains(marker))
}

/// Longest window title kept, in characters.
pub(crate) const MAX_TITLE_CHARS: usize = 300;
/// Longest URL kept, in characters.
pub(crate) const MAX_URL_CHARS: usize = 500;

/// The first `max` characters of `s`.
pub(crate) fn cap_chars(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((end, _)) => s[..end].to_string(),
        None => s.to_string(),
    }
}

/// A page address reduced to what is safe to keep: scheme, host and path.
/// The query string and fragment (sign-in tokens, session ids) and any
/// user:password are dropped; `data:`, `blob:` and `javascript:` URLs yield
/// `None`. Capped at `MAX_URL_CHARS`.
pub(crate) fn reduce_url(raw: &str) -> Option<String> {
    let raw = raw.trim();
    let scheme_end = raw.find(':')?;
    let scheme = raw[..scheme_end].to_ascii_lowercase();
    if scheme.is_empty()
        || !scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    {
        return None;
    }
    if matches!(scheme.as_str(), "data" | "blob" | "javascript" | "vbscript") {
        return None;
    }
    let rest = &raw[scheme_end + 1..];
    let rest = rest.split(['?', '#']).next().unwrap_or("");
    let reduced = if let Some(hier) = rest.strip_prefix("//") {
        let (authority, path) = match hier.find('/') {
            Some(i) => (&hier[..i], &hier[i..]),
            None => (hier, ""),
        };
        let host = authority.rsplit('@').next().unwrap_or(authority);
        format!("{scheme}://{host}{path}")
    } else {
        format!("{scheme}:{rest}")
    };
    if reduced.len() <= scheme.len() + 3 && rest.is_empty() {
        return None;
    }
    Some(cap_chars(&reduced, MAX_URL_CHARS))
}

/// Which end of a UTF-16 window to keep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Keep {
    Head,
    Tail,
}

/// Decodes at most `max_units` UTF-16 units of `units`, from `keep`'s end.
/// A surrogate half left at a cut edge is dropped instead of turned into a
/// replacement character.
pub(crate) fn utf16_window(units: &[u16], max_units: usize, keep: Keep) -> String {
    let kept = units.len().min(max_units);
    let mut slice = match keep {
        Keep::Head => &units[..kept],
        Keep::Tail => &units[units.len() - kept..],
    };
    let is_high = |u: u16| (0xD800..=0xDBFF).contains(&u);
    let is_low = |u: u16| (0xDC00..=0xDFFF).contains(&u);
    if let Some(&first) = slice.first() {
        if is_low(first) {
            slice = &slice[1..];
        }
    }
    if let Some(&last) = slice.last() {
        if is_high(last) {
            slice = &slice[..slice.len() - 1];
        }
    }
    String::from_utf16_lossy(slice)
}

/// A `CFRange` in UTF-16 units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UnitRange {
    pub location: i64,
    pub length: i64,
}

/// The three reads around a caret or selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct CaretRanges {
    pub before: Option<UnitRange>,
    pub selected: Option<UnitRange>,
    pub after: Option<UnitRange>,
}

/// Before the caret, the selection, and after it, in UTF-16 units.
///
/// `selection` is `AXSelectedTextRange`, `total` is `AXNumberOfCharacters`
/// (without it the after part is skipped, since asking past the end fails).
/// A selection longer than `max_selection` is skipped, but its surroundings
/// are still read. Returns `None` for a nonsensical selection.
pub(crate) fn caret_ranges(
    selection: UnitRange,
    total: Option<i64>,
    max_before: i64,
    max_selection: i64,
    max_after: i64,
) -> Option<CaretRanges> {
    if selection.location < 0 || selection.length < 0 {
        return None;
    }
    // A selection that runs past the reported end is clamped to it.
    let (location, length) = match total {
        Some(t) if t >= 0 => {
            let loc = selection.location.min(t);
            (loc, selection.length.min(t - loc))
        }
        _ => (selection.location, selection.length),
    };
    let end = location.saturating_add(length);
    let mut out = CaretRanges::default();
    if location > 0 && max_before > 0 {
        let start = location.saturating_sub(max_before).max(0);
        out.before = Some(UnitRange {
            location: start,
            length: location - start,
        });
    }
    if length > 0 && length <= max_selection {
        out.selected = Some(UnitRange { location, length });
    }
    if let Some(t) = total {
        if t > end && max_after > 0 {
            out.after = Some(UnitRange {
                location: end,
                length: (t - end).min(max_after),
            });
        }
    }
    Some(out)
}

/// The file name of an `AXDocument` / `AXFilename` value: a `file://` URL or
/// a plain path. Directories are dropped; other URL schemes (web pages) yield
/// `None`, since the page address is reported separately.
pub(crate) fn document_basename(raw: &str) -> Option<String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    let path = if let Some(rest) = strip_prefix_ignore_case(raw, "file://") {
        // file://localhost/path or file:///path
        let rest = rest.strip_prefix("localhost").unwrap_or(rest);
        let rest = rest.split(['?', '#']).next().unwrap_or(rest);
        percent_decode(rest)
    } else if raw.contains("://") {
        return None;
    } else {
        raw.to_string()
    };
    let name = path.trim_end_matches('/').rsplit('/').next()?.trim();
    if name.is_empty() || name == "." || name == ".." {
        return None;
    }
    // A file name is at most 255 bytes on APFS; anything longer is not one.
    if name.len() > 255 {
        return None;
    }
    Some(name.to_string())
}

fn strip_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len()
        && s.is_char_boundary(prefix.len())
        && s[..prefix.len()].eq_ignore_ascii_case(prefix)
    {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = |b: u8| (b as char).to_digit(16);
            if let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Whether the app bundle at `bundle_path` embeds Chromium (Chrome, Edge,
/// Brave, Arc, and every Electron app): one of its frameworks carries
/// Chromium's `chrome_100_percent.pak` resource.
pub(crate) fn is_chromium_bundle(bundle_path: &std::path::Path) -> bool {
    let Ok(entries) = std::fs::read_dir(bundle_path.join("Contents/Frameworks")) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        path.extension().is_some_and(|e| e == "framework")
            && path.join("Resources/chrome_100_percent.pak").exists()
    })
}

/// Appends `value` to `text` on its own line within `max_bytes`. Returns
/// whether there is room for more.
pub(crate) fn append_bounded(text: &mut String, value: &str, max_bytes: usize) -> bool {
    let value = value.trim();
    if value.is_empty() {
        return text.len() < max_bytes;
    }
    let room = max_bytes.saturating_sub(text.len() + 1);
    if room == 0 {
        return false;
    }
    let mut end = value.len().min(room);
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    if end == 0 {
        return false;
    }
    if !text.is_empty() {
        text.push('\n');
    }
    text.push_str(&value[..end]);
    end == value.len() && text.len() < max_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(location: i64, length: i64) -> UnitRange {
        UnitRange { location, length }
    }

    #[test]
    fn caret_in_the_middle_reads_both_sides() {
        let c = caret_ranges(r(5000, 0), Some(10_000), 1000, 2000, 1000).unwrap();
        assert_eq!(c.before, Some(r(4000, 1000)));
        assert_eq!(c.selected, None);
        assert_eq!(c.after, Some(r(5000, 1000)));
    }

    #[test]
    fn caret_near_the_edges_is_clamped() {
        let c = caret_ranges(r(10, 0), Some(25), 1000, 2000, 1000).unwrap();
        assert_eq!(c.before, Some(r(0, 10)));
        assert_eq!(c.after, Some(r(10, 15)));
        let c = caret_ranges(r(0, 0), Some(0), 1000, 2000, 1000).unwrap();
        assert_eq!(c, CaretRanges::default());
        let c = caret_ranges(r(25, 0), Some(25), 1000, 2000, 1000).unwrap();
        assert_eq!(c.before, Some(r(0, 25)));
        assert_eq!(c.after, None);
    }

    #[test]
    fn selection_is_read_and_surroundings_start_at_its_ends() {
        let c = caret_ranges(r(100, 50), Some(1000), 1000, 2000, 1000).unwrap();
        assert_eq!(c.before, Some(r(0, 100)));
        assert_eq!(c.selected, Some(r(100, 50)));
        assert_eq!(c.after, Some(r(150, 850)));
    }

    #[test]
    fn oversized_selection_is_skipped_but_surroundings_kept() {
        let c = caret_ranges(r(100, 5000), Some(10_000), 1000, 2000, 1000).unwrap();
        assert_eq!(c.selected, None);
        assert_eq!(c.before, Some(r(0, 100)));
        assert_eq!(c.after, Some(r(5100, 1000)));
    }

    #[test]
    fn unknown_total_skips_after_and_bad_ranges_are_none() {
        let c = caret_ranges(r(50, 0), None, 1000, 2000, 1000).unwrap();
        assert_eq!(c.before, Some(r(0, 50)));
        assert_eq!(c.after, None);
        assert!(caret_ranges(r(-1, 0), None, 1000, 2000, 1000).is_none());
        assert!(caret_ranges(r(0, -3), None, 1000, 2000, 1000).is_none());
    }

    #[test]
    fn selection_past_the_end_is_clamped() {
        let c = caret_ranges(r(90, 50), Some(100), 1000, 2000, 1000).unwrap();
        assert_eq!(c.selected, Some(r(90, 10)));
        assert_eq!(c.after, None);
    }

    #[test]
    fn utf16_window_keeps_the_right_end() {
        let units: Vec<u16> = "hello world".encode_utf16().collect();
        assert_eq!(utf16_window(&units, 5, Keep::Head), "hello");
        assert_eq!(utf16_window(&units, 5, Keep::Tail), "world");
        assert_eq!(utf16_window(&units, 100, Keep::Tail), "hello world");
        assert_eq!(utf16_window(&[], 5, Keep::Head), "");
    }

    #[test]
    fn utf16_window_drops_split_surrogates() {
        // "a😀b": a, high, low, b
        let units: Vec<u16> = "a😀b".encode_utf16().collect();
        assert_eq!(units.len(), 4);
        // Head of 2 ends on the high half: dropped.
        assert_eq!(utf16_window(&units, 2, Keep::Head), "a");
        // Tail of 2 starts on the low half: dropped.
        assert_eq!(utf16_window(&units, 2, Keep::Tail), "b");
        assert_eq!(utf16_window(&units, 3, Keep::Head), "a😀");
        assert_eq!(utf16_window(&units, 3, Keep::Tail), "😀b");
    }

    #[test]
    fn basenames_drop_directories() {
        assert_eq!(
            document_basename("file:///Users/me/Projects/x/src/main.rs").as_deref(),
            Some("main.rs")
        );
        assert_eq!(
            document_basename("file://localhost/Users/me/My%20Notes.txt").as_deref(),
            Some("My Notes.txt")
        );
        assert_eq!(
            document_basename("/Users/me/Docs/Report%20draft.docx").as_deref(),
            Some("Report%20draft.docx")
        );
        assert_eq!(
            document_basename("file:///Users/me/Some%20Folder/").as_deref(),
            Some("Some Folder")
        );
        assert_eq!(
            document_basename("file:///Users/me/caf%C3%A9.md").as_deref(),
            Some("café.md")
        );
        assert_eq!(document_basename("plain.txt").as_deref(), Some("plain.txt"));
        assert_eq!(document_basename("https://example.com/a/b.html"), None);
        assert_eq!(document_basename(""), None);
        assert_eq!(document_basename("file:///"), None);
        assert_eq!(document_basename("100%"), Some("100%".to_string()));
    }

    #[test]
    fn exclusion_matching() {
        assert!(is_excluded_bundle("com.1password.1password", &[]));
        assert!(is_excluded_bundle("COM.APPLE.PASSWORDS", &[]));
        assert!(is_excluded_bundle("com.apple.keychainaccess", &[]));
        assert!(!is_excluded_bundle("com.apple.TextEdit", &[]));
        assert!(!is_excluded_bundle("", &[]));
        let extra = vec![" com.tinyspeck.slackmacgap ".to_string()];
        assert!(is_excluded_bundle("com.tinyspeck.slackmacgap", &extra));
        // Prefix is not a match.
        assert!(!is_excluded_bundle("com.1password", &[]));
    }

    #[test]
    fn private_windows_are_recognised() {
        assert!(is_private_marker("New Tab - Google Chrome (Incognito)"));
        assert!(is_private_marker("Mozilla Firefox Private Browsing"));
        assert!(is_private_marker("Bing - [InPrivate] - Microsoft Edge"));
        assert!(is_private_marker("Private Browsing"));
        assert!(is_private_marker("Example Domain, Private Browsing"));
        assert!(is_private_marker("新标签页 - Google Chrome（无痕模式）"));
        assert!(is_private_marker("無痕模式"));
        assert!(is_private_marker("Example，无痕浏览"));
        assert!(is_private_marker("Example，私密瀏覽"));
        assert!(!is_private_marker("main.rs - Handy++ - Cursor"));
        assert!(!is_private_marker("Privacy settings"));
    }

    #[test]
    fn browser_rule() {
        for id in [
            "com.apple.Safari",
            "com.google.Chrome",
            "com.google.Chrome.canary",
            "COM.MICROSOFT.EDGEMAC.Dev",
            "company.thebrowser.Browser",
            "org.mozilla.firefox",
            "app.zen-browser.zen",
            "com.kagi.kagimacOS",
            "com.duckduckgo.macos.browser",
        ] {
            assert!(is_browser_bundle(id), "{id}");
        }
        for id in [
            "",
            "com.apple.TextEdit",
            "com.google.Chromeish",
            "com.anthropic.claudefordesktop",
            "com.microsoft.VSCode",
        ] {
            assert!(!is_browser_bundle(id), "{id}");
        }
    }

    #[test]
    fn urls_are_reduced() {
        assert_eq!(
            reduce_url("https://example.com/a/b?token=secret#frag").as_deref(),
            Some("https://example.com/a/b")
        );
        assert_eq!(
            reduce_url("https://user:pw@example.com:8443/x").as_deref(),
            Some("https://example.com:8443/x")
        );
        assert_eq!(
            reduce_url("HTTPS://Example.com").as_deref(),
            Some("https://Example.com")
        );
        assert_eq!(
            reduce_url("file:///Users/me/a.html?x").as_deref(),
            Some("file:///Users/me/a.html")
        );
        assert_eq!(reduce_url("about:blank").as_deref(), Some("about:blank"));
        assert_eq!(reduce_url("data:text/html,<b>x</b>"), None);
        assert_eq!(reduce_url("blob:https://example.com/uuid"), None);
        assert_eq!(reduce_url("javascript:alert(1)"), None);
        assert_eq!(reduce_url("JavaScript:void(0)"), None);
        assert_eq!(reduce_url("not a url"), None);
        assert_eq!(reduce_url(""), None);
        let long = format!("https://example.com/{}", "é".repeat(800));
        assert_eq!(reduce_url(&long).unwrap().chars().count(), MAX_URL_CHARS);
    }

    #[test]
    fn title_cap() {
        assert_eq!(cap_chars("abc", 2), "ab");
        assert_eq!(cap_chars("abc", 3), "abc");
        assert_eq!(cap_chars("中文测试", 2), "中文");
        assert_eq!(cap_chars(&"x".repeat(1000), MAX_TITLE_CHARS).len(), 300);
    }

    #[test]
    fn append_bounded_respects_budget_and_boundaries() {
        let mut t = String::new();
        assert!(append_bounded(&mut t, "abc", 100));
        assert!(append_bounded(&mut t, "  ", 100));
        assert_eq!(t, "abc");
        assert!(!append_bounded(&mut t, "ééééé", 8));
        assert_eq!(t, "abc\néé");
        assert!(!append_bounded(&mut t, "x", 8));
    }

    #[test]
    fn chromium_detection_is_false_for_missing_bundles() {
        assert!(!is_chromium_bundle(std::path::Path::new(
            "/nonexistent/App.app"
        )));
    }

    #[test]
    fn warm_up_does_not_panic_and_is_repeatable() {
        warm_up();
        warm_up();
    }

    #[test]
    fn own_pid_and_bogus_pid_do_not_panic() {
        let opts = CaptureOptions {
            target_pid: Some(std::process::id() as i32),
            ..CaptureOptions::default()
        };
        let c = capture(&opts);
        assert!(c.text_before.is_empty() && c.visible_text.is_empty());
        assert!(c.skipped.is_some());
        let opts = CaptureOptions {
            target_pid: Some(i32::MAX),
            ..CaptureOptions::default()
        };
        let c = capture(&opts);
        assert!(c.is_empty());
    }
}
