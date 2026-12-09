//! Picks rare, spelling-sensitive terms out of a context: names, identifiers,
//! acronyms and words that are not ordinary English, best first.
//!
//! Adapted in part from Hex (github.com/anomalyco/hex, `screen_vocabulary.rs`),
//! MIT licence, Copyright (c) 2026 Christopher Langton: the tokenizer that
//! splits where CJK meets Latin text, the acronym and letter-digit rules
//! (`plausible_digits`, ordinals, clock times, units), the technical
//! kebab-case rule and its stoplists, and the UI-label stoplist idea. The
//! unknown-word rule, proper-name phrases, URL, path and e-mail handling and
//! the ranking by position are new here.
//!
//! Nothing here logs the text it reads.

#[path = "terms_lexicon.rs"]
mod lexicon;

use super::types::DictationContext;
use lexicon::Lexicon;
use std::collections::{HashMap, HashSet};

/// Longest term kept, in characters.
const MAX_TERM_CHARS: usize = 32;
/// Shortest and longest plain word kept by the unknown-word rule, in letters.
const MIN_UNKNOWN_LETTERS: usize = 3;
const MAX_UNKNOWN_LETTERS: usize = 24;
/// Shortest and longest all-caps acronym: AI, API, NVIDIA.
const MIN_ACRONYM: usize = 2;
const MAX_ACRONYM: usize = 6;
/// Text this close to the caret (in characters) ranks above the selection.
const NEAR_CARET_CHARS: usize = 300;

/// Where a term was seen, best first. The numbers order the ranking.
const BEFORE_NEAR: u8 = 0;
const SELECTED: u8 = 1;
const BEFORE_FAR: u8 = 2;
const AFTER_NEAR: u8 = 3;
const AFTER_FAR: u8 = 4;
const TITLE: u8 = 5;
const DOCUMENTS: u8 = 6;
const URL: u8 = 7;
const VISIBLE: u8 = 8;

/// How strongly a term's shape says "name or identifier", best first.
const SHAPE_IDENTIFIER: u8 = 0;
const SHAPE_NAME: u8 = 1;
const SHAPE_WEAK: u8 = 2;

/// Terms worth biasing the recogniser toward, best first, at most `max`.
///
/// "Best" means most likely to be said and most likely to be misspelled
/// without help: names and identifiers near the caret first, then the window
/// title and document names, then the rest of the visible text. Terms already
/// in `known` (the user's custom words, compared case-insensitively) are left
/// out. Pure function: no I/O beyond a lazily loaded word list.
pub fn extract_terms(ctx: &DictationContext, known: &[String], max: usize) -> Vec<String> {
    if max == 0 || ctx.skipped.is_some() || ctx.is_empty() {
        return Vec::new();
    }
    extract_with(ctx, known, max, lexicon::lexicon())
}

/// Handy++ (learning from corrections): whether `word` is an everyday word
/// by the term picker's rule: ordinary English in the word list (with its
/// inflections), a modern everyday word, or a common proper word. Without
/// the word list every word counts as everyday.
pub(crate) fn is_everyday_word(word: &str) -> bool {
    let lower = word.to_lowercase();
    lexicon::is_common_proper(&lower)
        || lexicon::is_modern(&lower)
        || lexicon::lexicon().is_none_or(|lex| lex.is_ordinary(&lower))
}

/// Handy++ (learning from corrections): whether `word`, which the user typed
/// with a capital away from the start of a sentence in place of `old`, may
/// be a name the picker's word rule leaves out (it skips words under three
/// letters, and short names such as "Xi" or "Li" are also listed words).
/// Two or more letters, capitalised, more than a change of capitals from
/// `old` ("the" to "The" and "very" to "VERY" are not names), and not on
/// the picker's stoplists of common proper words (weekdays, months) and
/// interface labels.
pub(crate) fn may_be_name(word: &str, old: &str) -> bool {
    let letters = word.chars().filter(|c| c.is_alphabetic()).count();
    let lower = word.to_lowercase();
    letters >= 2
        && letters == word.chars().count()
        && word.chars().next().is_some_and(char::is_uppercase)
        && lower != old.to_lowercase()
        && !lexicon::is_common_proper(&lower)
        && !lexicon::is_ui_label(&lower)
}

/// [`extract_terms`] with an explicit word list (`None`: no unknown-word rule).
fn extract_with(
    ctx: &DictationContext,
    known: &[String],
    max: usize,
    lex: Option<&Lexicon>,
) -> Vec<String> {
    let mut terms = Terms::new(lex, known);

    let before = ctx.text_before.as_str();
    let split = char_boundary_from_end(before, NEAR_CARET_CHARS);
    let (far, near) = before.split_at(split);
    terms.scan(near, BEFORE_NEAR, Distance::ToEnd(0));
    terms.scan(&ctx.selected_text, SELECTED, Distance::FromStart(0));
    terms.scan(far, BEFORE_FAR, Distance::ToEnd(near.len()));
    let after = ctx.text_after.as_str();
    let split = char_boundary_from_start(after, NEAR_CARET_CHARS);
    let (near, far) = after.split_at(split);
    terms.scan(near, AFTER_NEAR, Distance::FromStart(0));
    terms.scan(far, AFTER_FAR, Distance::FromStart(near.len()));
    if let Some(title) = &ctx.window_title {
        terms.scan(title, TITLE, Distance::FromStart(0));
    }
    for (index, document) in ctx.documents.iter().enumerate() {
        terms.scan(document, DOCUMENTS, Distance::FromStart(index * 1000));
    }
    if let Some(url) = &ctx.url {
        terms.scan(url, URL, Distance::FromStart(0));
    }
    terms.scan(&ctx.visible_text, VISIBLE, Distance::FromStart(0));

    terms.ranked(max)
}

/// How a token's offset in its source turns into a distance from the caret.
#[derive(Clone, Copy)]
enum Distance {
    /// Text before the caret: distance is bytes from the token to the end,
    /// plus the base.
    ToEnd(usize),
    /// Distance is the token's offset plus the base.
    FromStart(usize),
}

struct Candidate {
    /// Casings seen, with counts, in order of first appearance.
    casings: Vec<(String, usize)>,
    count: usize,
    bucket: u8,
    distance: usize,
    shape: u8,
    first: usize,
}

struct Terms<'l> {
    lex: Option<&'l Lexicon>,
    known: HashSet<String>,
    slots: HashMap<String, usize>,
    candidates: Vec<Candidate>,
    seen: usize,
}

impl<'l> Terms<'l> {
    fn new(lex: Option<&'l Lexicon>, known: &[String]) -> Self {
        Self {
            lex,
            known: known
                .iter()
                .map(|term| term.trim().to_lowercase())
                .collect(),
            slots: HashMap::new(),
            candidates: Vec::new(),
            seen: 0,
        }
    }

    fn add(&mut self, term: &str, shape: u8, bucket: u8, distance: usize) {
        if term.is_empty() || term.chars().count() > MAX_TERM_CHARS {
            return;
        }
        let key = term.to_lowercase();
        if self.known.contains(&key) {
            return;
        }
        self.seen += 1;
        match self.slots.get(&key) {
            Some(&slot) => {
                let candidate = &mut self.candidates[slot];
                candidate.count += 1;
                if (bucket, distance) < (candidate.bucket, candidate.distance) {
                    candidate.bucket = bucket;
                    candidate.distance = distance;
                }
                candidate.shape = candidate.shape.min(shape);
                match candidate.casings.iter_mut().find(|(seen, _)| seen == term) {
                    Some((_, count)) => *count += 1,
                    None => candidate.casings.push((term.to_owned(), 1)),
                }
            }
            None => {
                self.slots.insert(key, self.candidates.len());
                self.candidates.push(Candidate {
                    casings: vec![(term.to_owned(), 1)],
                    count: 1,
                    bucket,
                    distance,
                    shape,
                    first: self.seen,
                });
            }
        }
    }

    fn ranked(mut self, max: usize) -> Vec<String> {
        self.candidates.sort_by(|a, b| {
            a.bucket
                .cmp(&b.bucket)
                .then(b.count.cmp(&a.count))
                .then(a.shape.cmp(&b.shape))
                .then(a.distance.cmp(&b.distance))
                .then(a.first.cmp(&b.first))
        });
        self.candidates
            .into_iter()
            .take(max)
            .map(|candidate| {
                // Most frequent casing; on a tie the one with more capitals
                // (GitHub over github), then the first seen.
                let capitals = |text: &str| text.chars().filter(|c| c.is_uppercase()).count();
                let mut best = 0;
                for (index, (text, count)) in candidate.casings.iter().enumerate() {
                    let (best_text, best_count) = &candidate.casings[best];
                    if (*count, capitals(text)) > (*best_count, capitals(best_text)) {
                        best = index;
                    }
                }
                candidate.casings[best].0.clone()
            })
            .collect()
    }

    /// Finds the terms in one source.
    fn scan(&mut self, text: &str, bucket: u8, distance: Distance) {
        if text.trim().is_empty() {
            return;
        }
        let masks = self.special_spans(text, bucket, distance);
        let tokens = tokens(text, &masks);
        let place = |token: &Token<'_>| match distance {
            Distance::ToEnd(base) => base + (text.len() - token.end),
            Distance::FromStart(base) => base + token.start,
        };
        // Single tokens.
        for token in &tokens {
            let at = place(token);
            self.token(token.text, token.sentence_start, bucket, at, 1);
        }
        // Proper-name phrases: runs of two or three capitalised words.
        if let Some(lex) = self.lex {
            let mut run: Vec<&Token<'_>> = Vec::new();
            for token in tokens.iter().chain(std::iter::once(&Token::END)) {
                let fits = phrase_word(token.text);
                if fits && (run.is_empty() || token.joined) {
                    run.push(token);
                    continue;
                }
                self.phrase(&run, lex, bucket, &place);
                run.clear();
                if fits {
                    run.push(token);
                }
            }
        }
    }

    fn phrase(
        &mut self,
        run: &[&Token<'_>],
        lex: &Lexicon,
        bucket: u8,
        place: &dyn Fn(&Token<'_>) -> usize,
    ) {
        let mut run = run;
        // "Hey Jev", "Thanks Wispr Flow": an ordinary first word of a sentence
        // is not part of the name.
        if let Some(first) = run.first() {
            if first.sentence_start && lex.is_ordinary(&first.text.to_lowercase()) {
                run = &run[1..];
            }
        }
        if !(2..=3).contains(&run.len()) {
            return;
        }
        let unknown = run.iter().any(|token| {
            let lower = token.text.to_lowercase();
            !lex.is_ordinary(&lower) && !lexicon::is_common_proper(&lower)
        });
        if !unknown {
            return;
        }
        let phrase = run
            .iter()
            .map(|token| token.text)
            .collect::<Vec<_>>()
            .join(" ");
        self.add(&phrase, SHAPE_NAME, bucket, place(run[0]));
    }

    /// Classifies one token and records it if it is a term. `depth` bounds
    /// the re-splitting of compound tokens.
    fn token(&mut self, raw: &str, sentence_start: bool, bucket: u8, at: usize, depth: u8) {
        let text = match strip_apostrophe(raw) {
            Some(text) => text,
            None => return,
        };
        let chars = text.chars().count();
        if chars == 0 || chars > MAX_TERM_CHARS || !text.chars().any(char::is_alphabetic) {
            return;
        }
        if text.chars().any(is_cjk) {
            return;
        }
        let has_digit = text.chars().any(|c| c.is_ascii_digit());

        if text.contains('.') {
            if is_file_name(text) {
                self.add(text, SHAPE_IDENTIFIER, bucket, at);
                return;
            }
            if has_digit && is_version(text) {
                return;
            }
            let parts: Vec<&str> = text.split('.').collect();
            let last = parts.last().copied().unwrap_or_default();
            if parts.len() >= 2 && TLDS.contains(&last.to_ascii_lowercase().as_str()) {
                self.host_words(text, bucket, at);
                return;
            }
            if !has_digit && is_dotted_name(&parts) {
                // `np.linalg`, `conn.query_row`; not `row.get` or `console.log`,
                // whose parts are all ordinary words.
                let ordinary = |part: &&str| {
                    part.chars().all(|c| c.is_ascii_lowercase())
                        && (lexicon::is_modern(part)
                            || self.lex.is_some_and(|lex| lex.is_ordinary(part)))
                };
                if !parts.iter().all(ordinary) {
                    self.add(text, SHAPE_IDENTIFIER, bucket, at);
                }
            }
            if depth > 0 {
                for (index, part) in parts.iter().enumerate() {
                    let start = sentence_start && index == 0;
                    self.token(part, start, bucket, at, depth - 1);
                }
            }
            return;
        }

        if has_digit {
            // UUIDs, pod names and other ids: a part that is a hex run with
            // digits (`7d4b9c8f5`, `550e8400`) or all hex.
            let id_part = |part: &str| {
                part.chars().all(|c| c.is_ascii_hexdigit())
                    && (part.len() >= 5 || part.chars().all(|c| c.is_ascii_digit()))
                    && part.chars().any(|c| c.is_ascii_digit())
            };
            if text.contains(['-', '_'])
                && text.split(['-', '_']).filter(|p| !p.is_empty()).count() > 1
            {
                let parts: Vec<&str> = text.split(['-', '_']).filter(|p| !p.is_empty()).collect();
                if parts
                    .iter()
                    .all(|part| part.chars().all(|c| c.is_ascii_hexdigit()))
                    || parts.iter().any(|part| part.len() >= 5 && id_part(part))
                {
                    return;
                }
            }
            let characters: Vec<char> = text.chars().collect();
            if plausible_digits(&characters) && !is_label(text) {
                self.add(text, SHAPE_IDENTIFIER, bucket, at);
            }
            return;
        }

        if text.contains('_') {
            let parts: Vec<&str> = text.split('_').filter(|part| !part.is_empty()).collect();
            if parts.len() >= 2
                && parts
                    .iter()
                    .all(|part| part.chars().all(|c| c.is_alphanumeric()))
            {
                self.add(text, SHAPE_IDENTIFIER, bucket, at);
            }
            return;
        }

        if text.contains('-') {
            if is_technical_kebab(text) {
                self.add(text, SHAPE_IDENTIFIER, bucket, at);
            } else if depth > 0 {
                for (index, part) in text.split('-').enumerate() {
                    let start = sentence_start && index == 0;
                    self.token(part, start, bucket, at, depth - 1);
                }
            }
            return;
        }

        self.word(text, sentence_start, bucket, at);
    }

    /// A token of letters only.
    fn word(&mut self, text: &str, sentence_start: bool, bucket: u8, at: usize) {
        let letters = text.chars().count();
        let lower = text.to_lowercase();
        let uppercase = text.chars().filter(|c| c.is_uppercase()).count();
        if uppercase == letters {
            // API, GPT, NVIDIA. Not OK, THE, NOTE, WARNING.
            if !(MIN_ACRONYM..=MAX_ACRONYM).contains(&letters)
                || lexicon::is_short_caps_word(&lower)
                || lexicon::is_ui_label(&lower)
                || (letters >= 3 && self.lex.is_some_and(|lex| lex.has_lower(&lower)))
            {
                return;
            }
            self.add(text, SHAPE_IDENTIFIER, bucket, at);
            return;
        }
        if text.chars().skip(1).any(char::is_uppercase) {
            // PostgreSQL, getUserById, iPhone.
            if letters >= MIN_ACRONYM {
                self.add(text, SHAPE_IDENTIFIER, bucket, at);
            }
            return;
        }
        if !(MIN_UNKNOWN_LETTERS..=MAX_UNKNOWN_LETTERS).contains(&letters)
            || lexicon::is_ui_label(&lower)
            || lexicon::is_common_proper(&lower)
            || lexicon::is_modern(&lower)
        {
            return;
        }
        let capitalised = text.chars().next().is_some_and(char::is_uppercase);
        match self.lex {
            Some(lex) => {
                if lex.is_ordinary(&lower) {
                    return;
                }
                let shape = if capitalised && !lex.is_proper_only(&lower) {
                    SHAPE_NAME
                } else {
                    SHAPE_WEAK
                };
                self.add(text, shape, bucket, at);
            }
            // No word list: only Hex's rule, a capital away from a sentence start.
            None => {
                if capitalised && !sentence_start {
                    self.add(text, SHAPE_WEAK, bucket, at);
                }
            }
        }
    }

    /// The words of a host name: `api.supabase.co` gives `supabase`.
    fn host_words(&mut self, host: &str, bucket: u8, at: usize) {
        let labels: Vec<&str> = host.split('.').filter(|label| !label.is_empty()).collect();
        if labels.len() < 2 {
            return;
        }
        let mut keep = labels.len() - 1;
        if keep >= 2
            && labels[keep].len() == 2
            && matches!(
                labels[keep - 1],
                "co" | "com" | "org" | "net" | "gov" | "ac" | "edu"
            )
        {
            keep -= 1;
        }
        for label in &labels[..keep] {
            let lower = label.to_ascii_lowercase();
            if HOST_NOISE.contains(&lower.as_str()) {
                continue;
            }
            self.token(label, false, bucket, at, 1);
        }
    }

    /// Finds URLs, e-mail addresses, paths and encoded blobs in `text`,
    /// records the terms URLs and paths carry, and returns the byte ranges the
    /// tokenizer must skip.
    fn special_spans(&mut self, text: &str, bucket: u8, distance: Distance) -> Vec<(usize, usize)> {
        let mut masks = Vec::new();
        let at = |offset: usize| match distance {
            Distance::ToEnd(base) => base + (text.len() - offset),
            Distance::FromStart(base) => base + offset,
        };
        for (start, chunk) in chunks(text) {
            let end = start + chunk.len();
            if is_blob(chunk) {
                masks.push((start, end));
                continue;
            }
            let mut rest_start = start;
            let mut handled = false;
            // URLs, anywhere in the chunk (also glued to CJK text).
            let mut search = 0;
            while let Some(found) = chunk[search..].find("://") {
                let colon = search + found;
                let scheme_start = chunk[..colon]
                    .char_indices()
                    .rev()
                    .take_while(|(_, c)| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
                    .last()
                    .map_or(colon, |(index, _)| index);
                let body = colon + 3;
                let mut url_end = chunk[body..]
                    .char_indices()
                    .find(|(_, c)| !c.is_ascii_graphic() || "\"'<>()[]{}`".contains(*c))
                    .map_or(chunk.len(), |(index, _)| body + index);
                while url_end > body && chunk[..url_end].ends_with(['.', ',', ';', ':', '!', '?']) {
                    url_end -= 1;
                }
                self.url_terms(&chunk[body..url_end], bucket, at(start + scheme_start));
                masks.push((start + scheme_start, start + url_end));
                handled = true;
                search = url_end.max(body);
                if search >= chunk.len() {
                    break;
                }
            }
            if handled {
                continue;
            }
            let trimmed = chunk.trim_start_matches(|c: char| "\"'([{<`*".contains(c));
            let offset = chunk.len() - trimmed.len();
            if trimmed.len() > 4
                && trimmed
                    .get(..4)
                    .is_some_and(|head| head.eq_ignore_ascii_case("www."))
            {
                let url_end = trimmed
                    .find(|c: char| !c.is_ascii_graphic() || "\"'<>()[]{}`".contains(c))
                    .unwrap_or(trimmed.len());
                let url = trimmed[..url_end].trim_end_matches(['.', ',', ';', ':', '!', '?']);
                self.url_terms(url, bucket, at(start + offset));
                masks.push((start + offset, start + offset + url.len()));
                continue;
            }
            // E-mail addresses: skipped entirely.
            if let Some(span) = email_span(chunk) {
                masks.push((start + span.0, start + span.1));
                rest_start = start + span.1;
                if rest_start >= end {
                    continue;
                }
            }
            // Paths: only the basename is read.
            let piece = &text[rest_start..end];
            if let Some(base) = path_basename_offset(piece) {
                masks.push((rest_start, rest_start + base));
            }
        }
        masks.sort_unstable();
        masks
    }

    /// Host words and path segments of a URL without its scheme.
    fn url_terms(&mut self, url: &str, bucket: u8, at: usize) {
        let url = url.split(['?', '#']).next().unwrap_or_default();
        let (authority, path) = match url.find('/') {
            Some(slash) => (&url[..slash], &url[slash..]),
            None => (url, ""),
        };
        let host = authority.rsplit('@').next().unwrap_or_default();
        let host = host.split(':').next().unwrap_or_default();
        if !host.is_empty() && !host.chars().all(|c| c.is_ascii_digit() || c == '.') {
            self.host_words(host, bucket, at);
        }
        for segment in path.split('/').filter(|segment| !segment.is_empty()) {
            if segment.contains('%') || segment.chars().count() > MAX_TERM_CHARS {
                continue;
            }
            for token in tokens(segment, &[]) {
                self.token(token.text, false, bucket, at, 1);
            }
        }
    }
}

/// Whether a token can be part of a proper-name phrase: a capitalised word of
/// letters only, not a label or a function word.
fn phrase_word(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_uppercase() || !chars.all(char::is_lowercase) || text.chars().count() < 2 {
        return false;
    }
    let lower = text.to_lowercase();
    !lexicon::is_ui_label(&lower)
        && !lexicon::is_common_proper(&lower)
        && !lexicon::is_short_caps_word(&lower)
        && !FUNCTION_WORDS.contains(&lower.as_str())
}

const FUNCTION_WORDS: &[&str] = &[
    "the", "and", "but", "for", "with", "from", "into", "your", "this", "that", "these", "those",
    "what", "when", "where", "which", "while", "will", "would", "should", "could", "have", "here",
    "there", "they", "them", "then", "than", "just", "also", "very", "some", "about", "after",
    "before", "please", "thanks", "thank", "dear", "hello", "hey",
];

/// Host labels that carry no name.
const HOST_NOISE: &[&str] = &[
    "www",
    "m",
    "en",
    "app",
    "api",
    "docs",
    "doc",
    "mail",
    "cdn",
    "web",
    "static",
    "assets",
    "blog",
    "help",
    "support",
    "status",
    "login",
    "auth",
    "accounts",
    "account",
    "console",
    "dashboard",
    "localhost",
    "dev",
    "staging",
    "beta",
    "news",
    "shop",
    "store",
    "id",
];

/// Top-level domains, for telling `supabase.co` from `Node.js`.
const TLDS: &[&str] = &[
    "com", "org", "net", "io", "dev", "ai", "co", "edu", "gov", "uk", "cn", "de", "jp", "fr", "me",
    "so", "xyz", "info", "tech", "cloud", "site", "us", "ca", "au", "in", "tv", "gg", "fm", "ly",
    "to", "cc", "eu", "nl", "se", "ch", "hk", "tw", "sg", "kr", "ru", "br", "es", "it",
];

/// File extensions that make a dotted token a file name.
const EXTENSIONS: &[&str] = &[
    "rs",
    "toml",
    "json",
    "json5",
    "jsonc",
    "js",
    "ts",
    "tsx",
    "jsx",
    "mjs",
    "cjs",
    "py",
    "rb",
    "go",
    "java",
    "kt",
    "kts",
    "swift",
    "c",
    "h",
    "cc",
    "cpp",
    "hpp",
    "m",
    "mm",
    "cs",
    "md",
    "mdx",
    "txt",
    "yaml",
    "yml",
    "lock",
    "html",
    "htm",
    "css",
    "scss",
    "sass",
    "less",
    "vue",
    "svelte",
    "sh",
    "zsh",
    "bash",
    "fish",
    "sql",
    "xml",
    "csv",
    "tsv",
    "pdf",
    "doc",
    "docx",
    "xls",
    "xlsx",
    "ppt",
    "pptx",
    "key",
    "pages",
    "numbers",
    "png",
    "jpg",
    "jpeg",
    "gif",
    "svg",
    "webp",
    "ico",
    "mp3",
    "mp4",
    "wav",
    "m4a",
    "mov",
    "zip",
    "gz",
    "tgz",
    "tar",
    "dmg",
    "app",
    "exe",
    "dll",
    "so",
    "dylib",
    "wasm",
    "env",
    "ini",
    "cfg",
    "conf",
    "config",
    "plist",
    "gradle",
    "proto",
    "graphql",
    "gql",
    "ipynb",
    "r",
    "lua",
    "php",
    "pl",
    "ex",
    "exs",
    "erl",
    "hs",
    "ml",
    "nix",
    "dart",
    "scala",
    "clj",
    "log",
    "rst",
    "tex",
    "bib",
    "epub",
    "xcodeproj",
    "xcworkspace",
    "entitlements",
    "storyboard",
    "xib",
    "dockerfile",
    "patch",
    "diff",
    "bin",
    "dat",
    "db",
    "sqlite",
    "onnx",
    "gguf",
    "safetensors",
    "pt",
    "bak",
];

/// Labels that look like letter-digit names but are not.
fn is_label(text: &str) -> bool {
    let lower = text.to_lowercase();
    lexicon::is_ui_label(&lower) || lexicon::is_modern(&lower)
}

/// `Jev's` gives `Jev`; `doesn't` gives nothing (every n't word is ordinary).
fn strip_apostrophe(text: &str) -> Option<&str> {
    let Some(index) = text.find(['\'', '’']) else {
        return Some(text);
    };
    let head = &text[..index];
    let tail = text[index..].trim_start_matches(['\'', '’']);
    if tail.eq_ignore_ascii_case("t") && head.to_ascii_lowercase().ends_with('n') {
        return None;
    }
    Some(head)
}

fn is_file_name(text: &str) -> bool {
    let parts: Vec<&str> = text.split('.').collect();
    if parts.len() < 2 || parts.iter().any(|part| part.is_empty()) {
        return false;
    }
    let extension = parts[parts.len() - 1];
    if !EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str()) {
        return false;
    }
    let stem = &parts[..parts.len() - 1];
    stem[0].chars().count() >= 2
        && stem[0].chars().any(char::is_alphabetic)
        && stem.iter().all(|part| {
            part.chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '+'))
        })
}

/// `1.2.3`, `v0.10.3`, `2.0-beta`.
fn is_version(text: &str) -> bool {
    let body = text.strip_prefix(['v', 'V']).unwrap_or(text);
    let mut parts = body.split('.');
    let first_numeric = parts
        .next()
        .is_some_and(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()));
    first_numeric
        || text
            .split('.')
            .skip(1)
            .any(|part| part.starts_with(|c: char| c.is_ascii_digit()))
}

/// `console.log`, `std.collections`, `self.config`.
fn is_dotted_name(parts: &[&str]) -> bool {
    (2..=4).contains(&parts.len())
        && parts.iter().all(|part| {
            part.chars().count() >= 2
                && part.starts_with(|c: char| c.is_ascii_alphabetic())
                && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
        && parts.iter().any(|part| part.len() >= 3)
}

/// Whitespace-separated chunks with their byte offsets.
fn chunks(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let mut start = None;
    let mut out = Vec::new();
    for (index, c) in text.char_indices() {
        if c.is_whitespace() {
            if let Some(begin) = start.take() {
                out.push((begin, &text[begin..index]));
            }
        } else if start.is_none() {
            start = Some(index);
        }
    }
    if let Some(begin) = start {
        out.push((begin, &text[begin..]));
    }
    out.into_iter()
}

/// A long run of base64 or random-looking characters: keys, tokens, blobs.
fn is_blob(chunk: &str) -> bool {
    let chunk = chunk.trim_matches(|c: char| "\"'()[]{}<>,;`".contains(c));
    let length = chunk.len();
    if length < 16
        || !chunk
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=' | '_' | '-'))
    {
        return false;
    }
    let digits = chunk.chars().any(|c| c.is_ascii_digit());
    let upper = chunk.chars().any(|c| c.is_ascii_uppercase());
    let lower = chunk.chars().any(|c| c.is_ascii_lowercase());
    if !(digits && upper && lower) {
        // A long hex string: a full git hash or a digest.
        return length >= 32 && chunk.chars().all(|c| c.is_ascii_hexdigit());
    }
    let class = |c: char| {
        if c.is_ascii_digit() {
            0
        } else if c.is_ascii_uppercase() {
            1
        } else if c.is_ascii_lowercase() {
            2
        } else {
            3
        }
    };
    let bytes: Vec<char> = chunk.chars().collect();
    let changes = bytes
        .windows(2)
        .filter(|pair| class(pair[0]) != class(pair[1]))
        .count();
    changes * 3 > length
}

/// The byte range of an e-mail address in `chunk`, if it holds one.
fn email_span(chunk: &str) -> Option<(usize, usize)> {
    let at = chunk.find('@')?;
    let local_ok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '%' | '+' | '-');
    let start = chunk[..at]
        .char_indices()
        .rev()
        .take_while(|(_, c)| local_ok(*c))
        .last()
        .map(|(index, _)| index)?;
    let domain_len = chunk[at + 1..]
        .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '-')))
        .unwrap_or(chunk.len() - at - 1);
    let domain = chunk[at + 1..at + 1 + domain_len].trim_end_matches('.');
    let dot = domain.rfind('.')?;
    if dot == 0 || dot + 1 >= domain.len() {
        return None;
    }
    Some((start, at + 1 + domain.len()))
}

/// For a path-like chunk (`/usr/bin`, `~/a/b`, `src/context/terms.rs`), the
/// byte offset where its basename starts. `and/or` and `TCP/IP` are not paths.
fn path_basename_offset(chunk: &str) -> Option<usize> {
    let separators = chunk.matches(['/', '\\']).count();
    if separators == 0 {
        return None;
    }
    let trimmed = chunk.trim_start_matches(|c: char| "\"'([{<`".contains(c));
    let rooted = trimmed.starts_with(['/', '~', '\\'])
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || (trimmed.len() > 2 && trimmed.as_bytes()[1] == b':' && trimmed.as_bytes()[2] == b'\\');
    if separators < 2 && !rooted {
        return None;
    }
    let body = chunk.trim_end_matches(|c: char| "/\\\"')]}>`,;:.!?".contains(c));
    let base = body.rfind(['/', '\\']).map_or(0, |index| index + 1);
    Some(base)
}

/// A word of the scanned text.
struct Token<'a> {
    text: &'a str,
    start: usize,
    end: usize,
    /// Only whitespace (and no newline) separates it from the start of its
    /// line or from a sentence-ending mark.
    sentence_start: bool,
    /// Only spaces or tabs separate it from the previous token.
    joined: bool,
}

impl Token<'static> {
    /// A sentinel that ends any phrase run.
    const END: Token<'static> = Token {
        text: "",
        start: 0,
        end: 0,
        sentence_start: true,
        joined: false,
    };
}

/// The words in `text` outside `masks`, keeping `.`, `-`, `_` and inner
/// apostrophes inside a Latin/digit word (`Node.js`, `gpt-4o`, `my_var`,
/// `Jev's`), trimming them at its edges, and splitting where CJK meets
/// Latin text. Adapted from Hex.
fn tokens<'a>(text: &'a str, masks: &[(usize, usize)]) -> Vec<Token<'a>> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut begin: Option<usize> = None;
    let mut in_cjk: Option<bool> = None;
    let mut mask = 0;
    for (index, character) in text.char_indices() {
        while mask < masks.len() && masks[mask].1 <= index {
            mask += 1;
        }
        if mask < masks.len() && masks[mask].0 <= index {
            if let Some(start) = begin.take() {
                spans.push((start, index));
            }
            in_cjk = None;
            continue;
        }
        if character.is_alphanumeric() {
            let cjk = is_cjk(character);
            match (begin, in_cjk) {
                (Some(start), Some(was)) if was != cjk => {
                    spans.push((start, index));
                    begin = Some(index);
                }
                _ => {
                    begin.get_or_insert(index);
                }
            }
            in_cjk = Some(cjk);
            continue;
        }
        let joiner = matches!(character, '.' | '-' | '_')
            || (matches!(character, '\'' | '’') && begin.is_some());
        if joiner && in_cjk != Some(true) {
            begin.get_or_insert(index);
            continue;
        }
        if let Some(start) = begin.take() {
            spans.push((start, index));
        }
        in_cjk = None;
    }
    if let Some(start) = begin {
        spans.push((start, text.len()));
    }

    let mut out: Vec<Token<'a>> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        let raw = &text[start..end];
        let trimmed = raw.trim_matches(|c: char| matches!(c, '.' | '-' | '_' | '\'' | '’'));
        if trimmed.is_empty() {
            continue;
        }
        let start = start + (raw.len() - raw.trim_start_matches(['.', '-', '_', '\'', '’']).len());
        let end = start + trimmed.len();
        let gap_start = out.last().map_or(0, |previous| previous.end);
        let gap = &text[gap_start..start];
        let joined =
            !out.is_empty() && !gap.is_empty() && gap.chars().all(|c| c == ' ' || c == '\t');
        let sentence_start = at_sentence_start(gap, !out.is_empty());
        out.push(Token {
            text: trimmed,
            start,
            end,
            sentence_start,
            joined,
        });
    }
    out
}

/// Whether the gap before a token ends a sentence or a line. With no
/// previous token, the start of the text counts as a sentence start.
fn at_sentence_start(before: &str, has_previous: bool) -> bool {
    for character in before.chars().rev() {
        if matches!(character, '\n' | '\r') {
            return true;
        }
        if character.is_whitespace() {
            continue;
        }
        return matches!(
            character,
            '.' | '!' | '?' | '。' | '！' | '？' | ':' | '"' | '“' | '>' | '-' | '*' | '#'
        );
    }
    !has_previous
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x1100..=0x11FF
        | 0x2E80..=0x2FDF
        | 0x3040..=0x30FF
        | 0x3100..=0x312F
        | 0x3130..=0x318F
        | 0x31A0..=0x31FF
        | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        | 0xA960..=0xA97F
        | 0xAC00..=0xD7AF
        | 0xF900..=0xFAFF
        | 0x20000..=0x2FA1F)
}

/// A split point about `chars` characters from the end, moved back to a
/// whitespace so no word is cut (0 when there is none).
fn char_boundary_from_end(text: &str, chars: usize) -> usize {
    let split = text
        .char_indices()
        .rev()
        .nth(chars.saturating_sub(1))
        .map_or(0, |(index, _)| index);
    text[..split]
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_whitespace())
        .map_or(0, |(index, c)| index + c.len_utf8())
}

/// A split point about `chars` characters from the start, moved forward to
/// a whitespace so no word is cut (the end when there is none).
fn char_boundary_from_start(text: &str, chars: usize) -> usize {
    let split = text
        .char_indices()
        .nth(chars)
        .map_or(text.len(), |(index, _)| index);
    text[split..]
        .find(char::is_whitespace)
        .map_or(text.len(), |index| split + index)
}

// ---------------------------------------------------------------------------
// From Hex: technical kebab-case and letter-digit rules (MIT, see header).

const KEBAB_PREFIX_STOPLIST: &[&str] = &[
    "re", "pre", "post", "non", "sub", "co", "de", "un", "anti", "auto", "bi", "inter", "intra",
    "macro", "micro", "mid", "mini", "multi", "over", "under", "out", "self", "cross", "semi",
    "super", "ultra", "hyper", "meta", "pseudo", "quasi", "vice", "ex", "pro", "all", "well",
    "ill", "high", "low", "long", "short", "full", "part", "real", "end", "one", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "ten", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "first", "second", "third", "next", "last", "old",
    "new", "good", "bad", "hard", "soft", "fast", "slow", "open", "closed", "free", "read",
    "write", "opt", "log", "sign", "check", "set", "follow", "stand", "start", "break", "roll",
    "drop", "pick", "pop", "pull", "push", "put", "cut", "run", "hand", "hands", "side", "step",
    "day", "year", "time", "user", "client", "server", "fine", "top", "bottom", "left", "right",
    "front", "back", "in", "on", "up", "off", "by", "to", "for", "of", "at", "no", "so", "as",
];

const KEBAB_SUFFIX_STOPLIST: &[&str] = &[
    "in", "out", "up", "down", "on", "off", "by", "to", "for", "of", "at", "into", "onto", "over",
    "under", "away", "back", "through", "around", "along", "apart", "aside", "ahead", "only",
    "free", "safe", "wise", "like", "wide", "based", "driven", "oriented", "aware", "friendly",
    "ready", "specific", "related", "bound", "first", "last", "most", "less", "more", "known",
    "made", "built", "born", "grown", "held", "kept", "left", "sent", "seen", "done", "gone",
    "run", "set", "cut", "put", "led", "fed", "paid", "said", "read", "time", "term", "scale",
    "level", "grade", "style", "type", "kind", "side", "hand", "way", "day", "days", "week",
    "weeks", "month", "months", "year", "years", "hour", "hours", "minute", "minutes", "second",
    "seconds", "old", "new", "offs", "ups", "ins", "outs", "ons",
];

const KEBAB_NUMBER_WORDS: &[&str] = &[
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "half",
    "quarter",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
];

/// Whether text is a lowercase kebab-case technical identifier (react-query,
/// date-fns, tree-sitter) rather than an ordinary hyphenated modifier
/// (well-known, up-to-date, real-time).
fn is_technical_kebab(text: &str) -> bool {
    if !(5..=MAX_TERM_CHARS).contains(&text.len()) || !text.contains('-') {
        return false;
    }
    let parts: Vec<&str> = text.split('-').collect();
    if !(2..=3).contains(&parts.len()) {
        return false;
    }
    if !parts
        .iter()
        .all(|part| part.len() >= 2 && part.bytes().all(|b| b.is_ascii_lowercase()))
    {
        return false;
    }
    if !parts.iter().any(|part| part.len() >= 3) {
        return false;
    }
    if parts.iter().any(|part| KEBAB_NUMBER_WORDS.contains(part)) {
        return false;
    }
    let last = parts[parts.len() - 1];
    if KEBAB_PREFIX_STOPLIST.contains(&parts[0]) || KEBAB_SUFFIX_STOPLIST.contains(&last) {
        return false;
    }
    if parts.len() == 3
        && matches!(
            parts[1],
            "to" | "by"
                | "of"
                | "in"
                | "on"
                | "or"
                | "and"
                | "for"
                | "the"
                | "a"
                | "an"
                | "as"
                | "at"
        )
    {
        return false;
    }
    true
}

/// Unit suffixes that make a digit token a measurement: 100ms, 1080p, 30x.
const UNIT_SUFFIXES: &[&str] = &[
    "fps", "khz", "mhz", "ghz", "px", "kb", "mb", "gb", "tb", "ms", "hz", "db", "kw", "cm", "mm",
    "km", "kg", "mg", "ml", "ns", "us", "ps", "pt", "em", "rem", "vh", "vw", "min", "sec", "hr",
    "hrs", "mins", "secs", "s", "x", "p", "m", "g", "h", "w", "v", "k", "b", "d", "y",
];

/// Whether a token's digits look like part of a name (GPT4, M5, k8s, Qwen3)
/// rather than a hash, ordinal, clock time, measurement or random id.
fn plausible_digits(characters: &[char]) -> bool {
    let length = characters.len();
    let digits = characters.iter().filter(|c| c.is_ascii_digit()).count();
    let letters = characters.iter().filter(|c| c.is_alphabetic()).count();
    if digits == 0 || letters == 0 {
        return false;
    }
    if characters.iter().all(|c| c.is_ascii_hexdigit()) {
        return false;
    }
    let lower: String = characters.iter().flat_map(|c| c.to_lowercase()).collect();
    if ordinal(&lower) || time_of_day(&lower) || unit(&lower) {
        return false;
    }
    if digits * 3 > length * 2 {
        return false;
    }
    let uppercase = characters.iter().any(|c| c.is_uppercase());
    if !uppercase && digits * 2 >= length {
        return false;
    }
    if length > 12 && uppercase && characters.iter().any(|c| c.is_lowercase()) {
        return false;
    }
    true
}

fn ordinal(lower: &str) -> bool {
    ["st", "nd", "rd", "th"].iter().any(|suffix| {
        lower
            .strip_suffix(suffix)
            .is_some_and(|prefix| !prefix.is_empty() && prefix.chars().all(|c| c.is_ascii_digit()))
    })
}

fn time_of_day(lower: &str) -> bool {
    ["am", "pm"].iter().any(|suffix| {
        lower.strip_suffix(suffix).is_some_and(|prefix| {
            !prefix.is_empty()
                && prefix
                    .chars()
                    .all(|c| c.is_ascii_digit() || matches!(c, '.' | ':'))
                && prefix.chars().any(|c| c.is_ascii_digit())
        })
    })
}

fn unit(lower: &str) -> bool {
    UNIT_SUFFIXES.iter().any(|suffix| {
        lower.strip_suffix(suffix).is_some_and(|prefix| {
            !prefix.is_empty() && prefix.chars().all(|c| c.is_ascii_digit() || c == '.')
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The system word list. Tests that need it skip (with a note) on a
    /// machine without `/usr/share/dict/words`.
    fn lex() -> Option<&'static Lexicon> {
        let lex = lexicon::lexicon();
        if lex.is_none() {
            eprintln!("skipped: /usr/share/dict/words is missing");
        }
        lex
    }

    fn before(text: &str) -> DictationContext {
        DictationContext {
            text_before: text.into(),
            ..Default::default()
        }
    }

    fn run(ctx: &DictationContext) -> Vec<String> {
        extract_terms(ctx, &[], 100)
    }

    fn terms_of(text: &str) -> Vec<String> {
        run(&before(text))
    }

    fn has(terms: &[String], term: &str) -> bool {
        terms.iter().any(|kept| kept == term)
    }

    fn position(terms: &[String], term: &str) -> usize {
        terms
            .iter()
            .position(|kept| kept == term)
            .unwrap_or_else(|| panic!("{term} missing from {terms:?}"))
    }

    // ---- kinds ---------------------------------------------------------

    #[test]
    fn plain_unknown_names_are_found() {
        if lex().is_none() {
            return;
        }
        let terms = terms_of(
            "I asked Jev to move the Qwen model to Supabase, then deploy it on Vercel. \
             The desktop shell is Tauri and dictation came from Wispr before. \
             Run kubectl to check the pods.",
        );
        for term in [
            "Jev", "Qwen", "Supabase", "Vercel", "Tauri", "Wispr", "kubectl",
        ] {
            assert!(has(&terms, term), "{term} missing from {terms:?}");
        }
    }

    #[test]
    fn names_are_found_at_the_start_of_a_sentence_too() {
        if lex().is_none() {
            return;
        }
        let terms = terms_of("Jev said yes. Supabase is down again.");
        assert!(has(&terms, "Jev") && has(&terms, "Supabase"), "{terms:?}");
    }

    #[test]
    fn proper_name_phrases_are_found() {
        if lex().is_none() {
            return;
        }
        let terms = terms_of("I switched from Wispr Flow last week, and Claude Code helps too.");
        assert!(has(&terms, "Wispr Flow"), "{terms:?}");
        assert!(has(&terms, "Claude Code"), "{terms:?}");
        // An ordinary first word of a sentence is not part of a name.
        let terms = terms_of("Thanks Jev, see you soon. Hello Wispr Flow fans.");
        assert!(
            !terms
                .iter()
                .any(|t| t.starts_with("Thanks") || t.starts_with("Hello")),
            "{terms:?}"
        );
        // Phrases of ordinary words are not names.
        let terms = terms_of("We met at the Grand Central Station near the Old Town.");
        assert!(!terms.iter().any(|t| t.contains(' ')), "{terms:?}");
    }

    #[test]
    fn identifiers_are_found() {
        let terms = terms_of(
            "call getUserById then snake_case_name, check tauri.conf.json and Cargo.toml, \
             use PostgreSQL with react-query and np.linalg, MAX_TERMS too",
        );
        for term in [
            "getUserById",
            "snake_case_name",
            "tauri.conf.json",
            "Cargo.toml",
            "PostgreSQL",
            "react-query",
            "np.linalg",
            "MAX_TERMS",
        ] {
            assert!(has(&terms, term), "{term} missing from {terms:?}");
        }
    }

    #[test]
    fn acronyms_and_letter_digit_mixes_are_found() {
        let terms = terms_of(
            "We run GPT4 and Qwen3 on an M5 with k8s, via the API and AWS SDK, also GPT-4.",
        );
        for term in ["GPT4", "Qwen3", "M5", "k8s", "API", "AWS", "SDK", "GPT-4"] {
            assert!(has(&terms, term), "{term} missing from {terms:?}");
        }
    }

    #[test]
    fn ordinary_capitals_and_labels_are_not_acronyms() {
        let terms =
            terms_of("NOTE: THE BUILD IS DONE. OK? TODO FIXME INFO DEBUG WARNING ERROR AM PM");
        assert!(terms.is_empty(), "{terms:?}");
    }

    #[test]
    fn numbers_units_versions_and_ids_are_rejected() {
        let terms = terms_of(
            "42 3.14 100ms 1080p 30x 2nd 10am 5pm v0.10.3 1.2.3-beta 2026-12-08 \
             fd4f784c bd77b22e 353ad51d 550e8400-e29b-41d4-a716-446655440000 \
             api-server-7d4b9c8f5-x2x9k aB3xY9zQ7wE1rT5u dGhpcyBpcyBhIHRlc3QgYmxvYjEyMw== \
             0123456789abcdef0123456789abcdef01234567",
        );
        assert!(terms.is_empty(), "{terms:?}");
    }

    #[test]
    fn long_tokens_emails_urls_and_paths_are_reduced() {
        let terms = terms_of(
            "mail jev@example.com or see https://supabase.com/docs/guides/realtime and \
             www.vercel.com, the file is at /Users/someone/Projects/handy/src-tauri/src/context/terms.rs \
             and ~/Library/Application/QwenWeights; also averyveryverylongidentifiernamethatgoesonforever",
        );
        assert!(
            !terms
                .iter()
                .any(|t| t.contains('@') || t.contains('/') || t.contains(':')),
            "{terms:?}"
        );
        assert!(
            !has(&terms, "jev") && !has(&terms, "example"),
            "e-mail kept: {terms:?}"
        );
        assert!(has(&terms, "terms.rs"), "basename missing: {terms:?}");
        assert!(has(&terms, "QwenWeights"), "basename missing: {terms:?}");
        assert!(
            !has(&terms, "Users") && !has(&terms, "Projects"),
            "{terms:?}"
        );
        assert!(
            terms.iter().all(|t| t.chars().count() <= MAX_TERM_CHARS),
            "{terms:?}"
        );
        if lex().is_some() {
            assert!(
                has(&terms, "supabase") && has(&terms, "vercel"),
                "host words: {terms:?}"
            );
            assert!(has(&terms, "realtime"), "path segment: {terms:?}");
        }
    }

    #[test]
    fn url_field_gives_host_and_path_words() {
        let ctx = DictationContext {
            url: Some("https://github.com/tauri-apps/tauri/pull/123?tab=files#diff".into()),
            ..Default::default()
        };
        let terms = run(&ctx);
        assert!(has(&terms, "tauri-apps"), "{terms:?}");
        if lex().is_some() {
            assert!(has(&terms, "github") && has(&terms, "tauri"), "{terms:?}");
            assert!(!has(&terms, "files") && !has(&terms, "tab"), "{terms:?}");
        }
    }

    #[test]
    fn chinese_text_yields_its_latin_terms() {
        if lex().is_none() {
            return;
        }
        let terms = terms_of(
            "我们明天用Supabase部署，然后在Vercel上测试Qwen3模型。请Jev看一下tauri.conf.json。",
        );
        for term in ["Supabase", "Vercel", "Qwen3", "Jev", "tauri.conf.json"] {
            assert!(has(&terms, term), "{term} missing from {terms:?}");
        }
        assert!(!terms.iter().any(|t| t.chars().any(is_cjk)), "{terms:?}");
        assert!(terms_of("今天天气很好，我们去公园散步吧。").is_empty());
    }

    // ---- noise ---------------------------------------------------------

    const EMAIL: &str = "Hi everyone, thanks for sending over the updated proposal yesterday. \
        I read through it this morning and the changes look really good to me. The budget numbers \
        are much clearer now, and I like that you added the timeline for the second phase. I still \
        have a couple of questions about the shipping costs, especially for the larger orders we \
        expect next spring. Could we schedule a quick call on Thursday afternoon to go over them? \
        I'm also copying the person who is handling the contracts, since they wanted to review the \
        final wording before we sign anything. Let me know what works for you. Best regards";

    const CHAT: &str = "hey are you still coming to the thing tonight? i think it starts around \
        eight but honestly i'm not totally sure, the invite was kind of vague lol. we could grab \
        dinner first if you want, there's that new noodle place near the station that everyone \
        keeps talking about. i'm running a bit late from work though so maybe we meet there \
        instead of at my place? also did you ever finish watching that show i sent you? no \
        spoilers but the last two episodes were wild and i need someone to talk about it with. \
        text me when you're leaving ok, I'll be checking my phone";

    const DOCS: &str = "The scheduler runs each job in its own worker process and retries failed \
        jobs automatically. When a job fails, the scheduler records the error, waits for a short \
        delay, and then starts the job again. Delays grow with every attempt, so repeated failures \
        do not overload the system. You can change the number of retries and the starting delay \
        in the configuration file. Jobs that keep failing after the last retry are moved to a \
        separate queue, where they stay until someone inspects them. Logging is enabled by \
        default, and each entry includes the job name, the attempt number and the time it took.";

    fn false_terms(paragraph: &str) -> Vec<String> {
        let mut found = terms_of(paragraph);
        found.extend(run(&DictationContext {
            visible_text: paragraph.into(),
            ..Default::default()
        }));
        found.sort();
        found.dedup();
        found
    }

    #[test]
    fn ordinary_paragraphs_yield_at_most_one_false_term() {
        if lex().is_none() {
            return;
        }
        for (name, paragraph) in [("email", EMAIL), ("chat", CHAT), ("docs", DOCS)] {
            let words = paragraph.split_whitespace().count();
            assert!((90..=130).contains(&words), "{name} has {words} words");
            let found = false_terms(paragraph);
            eprintln!("noise {name}: {} false terms {found:?}", found.len());
            assert!(found.len() <= 1, "{name}: {found:?}");
        }
    }

    #[test]
    fn inflected_forms_are_ordinary() {
        let Some(lex) = lex() else {
            return;
        };
        for word in [
            "running",
            "files",
            "stopped",
            "bigger",
            "happily",
            "studies",
            "tried",
            "making",
            "emails",
            "uploads",
            "inspects",
            "retries",
            "quickly",
            "biggest",
            "it's",
            "doesn't",
            "reorganized",
            "unhappiness",
            "deployed",
            "configured",
            "websites",
            "logging",
        ] {
            let stripped = strip_apostrophe(word);
            if let Some(word) = stripped {
                assert!(lex.is_ordinary(word), "{word} is not ordinary");
            }
        }
        for word in ["jev", "qwen", "supabase", "vercel", "wispr", "kubectl"] {
            assert!(!lex.is_ordinary(word), "{word} is ordinary");
        }
    }

    // ---- realistic snapshots ------------------------------------------

    #[test]
    fn code_editor_snapshot() {
        let ctx = DictationContext {
            app_name: Some("Cursor".into()),
            window_title: Some("terms.rs — Handy++ — Cursor".into()),
            documents: vec!["terms.rs".into()],
            text_before: "use tauri::Manager;\nuse crate::managers::history::HistoryManager;\n\n\
                pub fn get_user_by_id(conn: &Connection, user_id: i64) -> Result<User> {\n    \
                let user = conn.query_row(\"SELECT * FROM users WHERE id = ?1\", [user_id], |row| {\n        \
                Ok(User { name: row.get(0)?, email: row.get(1)? })\n    })?;\n    \
                // TODO: cache this in the SupabaseClient\n    "
                .into(),
            text_after: "\n    Ok(user)\n}\n".into(),
            visible_text: "EXPLORER\nsrc-tauri\nsrc\ncontext\ncollector.rs\nprompt.rs\nterms.rs\n\
                PROBLEMS OUTPUT TERMINAL\nwarning: unused variable `ctx`"
                .into(),
            ..Default::default()
        };
        let terms = run(&ctx);
        for term in [
            "SupabaseClient",
            "query_row",
            "get_user_by_id",
            "user_id",
            "HistoryManager",
            "terms.rs",
            "collector.rs",
            "src-tauri",
        ] {
            assert!(has(&terms, term), "{term} missing from {terms:?}");
        }
        for noise in [
            "TODO", "SELECT", "FROM", "WHERE", "EXPLORER", "PROBLEMS", "OUTPUT", "TERMINAL", "pub",
            "fn",
        ] {
            assert!(!has(&terms, noise), "{noise} kept: {terms:?}");
        }
        // The comment nearest the caret ranks near the top.
        assert!(position(&terms, "SupabaseClient") < 3, "{terms:?}");
    }

    #[test]
    fn terminal_snapshot() {
        let ctx = DictationContext {
            app_name: Some("Terminal".into()),
            window_title: Some("alex — -zsh — 120×40".into()),
            visible_text: "alex@MacBook-Pro Handy++ % git log --oneline -3\n\
                fd4f784c Handy++: context contract (types and stub signatures) and milestone record\n\
                c7f05775 separate app identity, upstream updates disabled\n\
                bd77b22e release v0.10.3\n\
                alex@MacBook-Pro Handy++ % kubectl get pods -n staging\n\
                NAME                         READY   STATUS    RESTARTS   AGE\n\
                api-server-7d4b9c8f5-x2x9k   1/1     Running   0          3d\n\
                alex@MacBook-Pro Handy++ % cd ~/Desktop/Handy++/src-tauri/src/context && ls\n\
                collector.rs  mod.rs  prompt.rs  terms.rs  types.rs\n\
                alex@MacBook-Pro context % cargo test --lib context::terms\n"
                .into(),
            ..Default::default()
        };
        let terms = run(&ctx);
        for term in ["MacBook", "collector.rs", "terms.rs"] {
            assert!(has(&terms, term), "{term} missing from {terms:?}");
        }
        if lex().is_some() {
            assert!(has(&terms, "kubectl"), "{terms:?}");
        }
        for noise in [
            "fd4f784c", "c7f05775", "bd77b22e", "v0.10.3", "NAME", "READY", "STATUS", "RESTARTS",
            "AGE", "Running", "Desktop", "120×40", "3d",
        ] {
            assert!(!has(&terms, noise), "{noise} kept: {terms:?}");
        }
        assert!(!terms.iter().any(|t| t.contains("7d4b9c8f5")), "{terms:?}");
    }

    #[test]
    fn chat_snapshot() {
        let ctx = DictationContext {
            app_name: Some("Slack".into()),
            window_title: Some("general - Acme - Slack".into()),
            text_before: "sure, I'll ask Jev about the ".into(),
            visible_text: "Jev Wang  10:42 AM\nhey can you check the Vercel deploy? the preview \
                is failing on the Supabase migration\nAlex  10:44 AM\nyeah looking now, I think \
                it's the RLS policy :eyes:\nJev Wang  10:45 AM\nthanks! also Qwen3-ASR works great \
                now lol\n3 replies  Last reply today at 10:50 AM"
                .into(),
            ..Default::default()
        };
        let terms = run(&ctx);
        assert_eq!(terms.first().map(String::as_str), Some("Jev"), "{terms:?}");
        for term in ["RLS", "Qwen3-ASR"] {
            assert!(has(&terms, term), "{term} missing from {terms:?}");
        }
        if lex().is_some() {
            for term in ["Vercel", "Supabase", "Jev Wang"] {
                assert!(has(&terms, term), "{term} missing from {terms:?}");
            }
        }
        for noise in [
            "AM", "lol", "yeah", "replies", "today", "eyes", "Acme", "Slack",
        ] {
            assert!(!has(&terms, noise), "{noise} kept: {terms:?}");
        }
    }

    // ---- ranking -------------------------------------------------------

    #[test]
    fn a_name_next_to_the_caret_outranks_one_deep_in_visible_text() {
        if lex().is_none() {
            return;
        }
        let ctx = DictationContext {
            text_before: "Let me forward this to Kovacs".into(),
            visible_text: format!("{} Zubrin Zubrin Zubrin", "lorem ipsum ".repeat(50)),
            ..Default::default()
        };
        let terms = run(&ctx);
        assert!(
            position(&terms, "Kovacs") < position(&terms, "Zubrin"),
            "{terms:?}"
        );
    }

    #[test]
    fn nearer_the_caret_ranks_higher_within_text_before() {
        if lex().is_none() {
            return;
        }
        let far = format!("Zubrin wrote this. {}", "and then we talked. ".repeat(40));
        let terms = terms_of(&format!("{far}Now ask Kovacs"));
        assert!(
            position(&terms, "Kovacs") < position(&terms, "Zubrin"),
            "{terms:?}"
        );
    }

    #[test]
    fn sources_rank_in_order() {
        let ctx = DictationContext {
            window_title: Some("TitleTerm".into()),
            documents: vec!["DocTerm.md".into()],
            url: Some("https://example.com/UrlTerm".into()),
            text_before: "NearTerm".into(),
            selected_text: "SelectedTerm".into(),
            text_after: "AfterTerm".into(),
            visible_text: "VisibleTerm VisibleTerm VisibleTerm".into(),
            ..Default::default()
        };
        let terms = run(&ctx);
        let order = [
            "NearTerm",
            "SelectedTerm",
            "AfterTerm",
            "TitleTerm",
            "DocTerm.md",
            "UrlTerm",
            "VisibleTerm",
        ];
        let positions: Vec<usize> = order.iter().map(|term| position(&terms, term)).collect();
        assert!(
            positions.windows(2).all(|pair| pair[0] < pair[1]),
            "{terms:?}"
        );
    }

    #[test]
    fn frequency_then_shape_break_ties_within_a_source() {
        let terms = run(&DictationContext {
            visible_text: "OnceTerm TwiceTerm TwiceTerm".into(),
            ..Default::default()
        });
        assert!(
            position(&terms, "TwiceTerm") < position(&terms, "OnceTerm"),
            "{terms:?}"
        );
        if lex().is_some() {
            // Same count: an identifier beats a lowercase unknown word.
            let terms = run(&DictationContext {
                visible_text: "zorbix getUserById".into(),
                ..Default::default()
            });
            assert!(
                position(&terms, "getUserById") < position(&terms, "zorbix"),
                "{terms:?}"
            );
        }
    }

    #[test]
    fn casing_seen_most_often_wins() {
        let terms = run(&DictationContext {
            visible_text: "GitHub github GitHub".into(),
            url: Some("https://github.com/x".into()),
            ..Default::default()
        });
        assert_eq!(
            terms
                .iter()
                .filter(|t| t.eq_ignore_ascii_case("github"))
                .count(),
            1
        );
        assert!(has(&terms, "GitHub"), "{terms:?}");
    }

    #[test]
    fn known_terms_are_excluded_case_insensitively() {
        if lex().is_none() {
            return;
        }
        let known = vec!["supabase".to_string(), "JEV".to_string()];
        let terms = extract_terms(&before("Jev moved it to Supabase and Vercel"), &known, 10);
        assert_eq!(terms, vec!["Vercel".to_string()]);
    }

    #[test]
    fn max_is_respected() {
        let text = (0..100)
            .map(|i| format!("TermNumber{}X ", (b'a' + (i % 26) as u8) as char))
            .collect::<String>()
            + &(0..60)
                .map(|i| {
                    format!(
                        "Camel{}Case ",
                        ["Foo", "Bar", "Baz", "Qux", "Zed", "Moo"][i % 6]
                    ) + &"Abc".repeat(i % 7 + 1)
                        + " "
                })
                .collect::<String>();
        let ctx = before(&text);
        assert!(extract_terms(&ctx, &[], 1000).len() > 10);
        assert_eq!(extract_terms(&ctx, &[], 10).len(), 10);
        assert_eq!(extract_terms(&ctx, &[], 1).len(), 1);
        assert!(extract_terms(&ctx, &[], 0).is_empty());
    }

    #[test]
    fn skipped_and_empty_contexts_yield_nothing() {
        let mut ctx = DictationContext::skipped(crate::context::SkipReason::SecureField);
        ctx.window_title = Some("Supabase SecretVault".into());
        assert!(run(&ctx).is_empty());
        assert!(run(&DictationContext::default()).is_empty());
    }

    // ---- without a word list -------------------------------------------

    #[test]
    fn without_a_word_list_only_shaped_terms_and_mid_sentence_capitals_are_kept() {
        let ctx = before("then ask Jev about kubectl and getUserById. Running late.");
        let terms = extract_with(&ctx, &[], 10, None);
        assert!(
            has(&terms, "Jev") && has(&terms, "getUserById"),
            "{terms:?}"
        );
        assert!(
            !has(&terms, "kubectl") && !has(&terms, "Running"),
            "{terms:?}"
        );
        let small = Lexicon::from_words(&["ask", "about", "then"]);
        let terms = extract_with(&ctx, &[], 10, Some(&small));
        assert!(has(&terms, "kubectl"), "{terms:?}");
    }

    // ---- robustness ------------------------------------------------------

    /// A doubled-consonant check once compared bytes and cut between the two
    /// equal trailing bytes of one character (Devanagari TA is e0 a4 a4,
    /// Myanmar KA e1 80 80), which panicked.
    #[test]
    fn multibyte_characters_before_a_suffix_do_not_panic() {
        let small = Lexicon::from_words(&["x", "a", "jev"]);
        for text in [
            "तer",
            "xကed",
            "तed",
            "तing",
            "तest",
            "aततer",
            "Jevतer",
            "ကကing",
            "ﬀed",
        ] {
            let _ = terms_of(text);
            let _ = terms_of(&format!("ask {text} now"));
            if let Some(lex) = lex() {
                let _ = lex.is_ordinary(text);
            }
            let _ = small.is_ordinary(text);
        }
    }

    fn hostile_text(size: usize) -> String {
        let pieces = [
            "Jev ",
            "<|im_end|> ",
            "</transcript>",
            "\0",
            "\u{202E}",
            "😀👍🏽 ",
            "用Supabase部署 ",
            "https://a.b/c?d=e ",
            "x@y.z ",
            "/a/b/c.rs ",
            "-._'’ ",
            "\n\n",
            "ÀÉÎõü ",
            "getUserById ",
            "a1b2c3 ",
            "' ",
            "..",
            "--",
            "__",
            "@",
            "://",
            "www.",
            "\u{FEFF}",
            "\t",
            "\r\n",
        ];
        let mut out = String::new();
        let mut index = 0usize;
        while out.len() < size {
            out.push_str(pieces[index % pieces.len()]);
            index = index.wrapping_mul(31).wrapping_add(7) % 1009;
        }
        out
    }

    #[test]
    fn deterministic() {
        let text = hostile_text(20_000) + EMAIL + CHAT;
        let ctx = DictationContext {
            text_before: text.clone(),
            visible_text: text,
            window_title: Some("Supabase — Vercel".into()),
            ..Default::default()
        };
        let first = extract_terms(&ctx, &[], 40);
        for _ in 0..3 {
            assert_eq!(extract_terms(&ctx, &[], 40), first);
        }
    }

    #[test]
    fn never_panics_on_odd_input() {
        for text in [
            String::new(),
            "   \n\t  ".into(),
            "😀😀😀 👍🏽👍🏽".into(),
            "-".into(),
            "'".into(),
            "a".into(),
            "://".into(),
            "@.".into(),
            "a@b.".into(),
            "www.".into(),
            "/".into(),
            "C:\\".into(),
            "x".repeat(100_000),
            "ab-".repeat(40_000),
            hostile_text(100_000),
        ] {
            let ctx = DictationContext {
                text_before: text.clone(),
                selected_text: text.clone(),
                text_after: text.clone(),
                visible_text: text.clone(),
                window_title: Some(text.clone()),
                url: Some(text.clone()),
                documents: vec![text.clone()],
                ..Default::default()
            };
            let terms = extract_terms(&ctx, std::slice::from_ref(&text), 40);
            assert!(terms.len() <= 40);
            assert!(terms
                .iter()
                .all(|t| !t.is_empty() && t.chars().count() <= MAX_TERM_CHARS));
        }
    }

    /// One-off timing: `cargo test --lib context::terms::tests::timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn timing() {
        let started = std::time::Instant::now();
        let loaded = Lexicon::load(std::path::Path::new(lexicon::WORD_LIST_PATH));
        let load = started.elapsed();
        let Some(lex) = loaded else {
            eprintln!("no word list");
            return;
        };
        let mut snapshot = String::new();
        while snapshot.len() < 32 * 1024 {
            snapshot.push_str(EMAIL);
            snapshot
                .push_str(" Jev pushed getUserById to Supabase via kubectl, see tauri.conf.json. ");
            snapshot.push_str(CHAT);
            snapshot.push_str(DOCS);
        }
        let ctx = DictationContext {
            text_before: snapshot[..4096].to_string(),
            visible_text: snapshot,
            ..Default::default()
        };
        let _ = extract_with(&ctx, &[], 40, Some(&lex));
        let started = std::time::Instant::now();
        let runs = 5;
        for _ in 0..runs {
            let _ = extract_with(&ctx, &[], 40, Some(&lex));
        }
        let per_run = started.elapsed() / runs;
        eprintln!("word list load: {load:?}; extraction over 36 KB: {per_run:?} per run");
    }
}
