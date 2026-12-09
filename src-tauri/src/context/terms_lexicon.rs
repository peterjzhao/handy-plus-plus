//! "Ordinary English" for the term extractor: the system word list plus light
//! suffix handling, and the stoplists for words that list lacks.
//!
//! The word list is `/usr/share/dict/words` (Webster's Second, public
//! domain, about 235k entries, present on macOS). It has almost no inflected
//! forms and no modern vocabulary, so `is_ordinary` strips common suffixes
//! and prefixes before looking a word up, and `MODERN_WORDS` covers words
//! coined after 1934 that dictation text uses every day. When the list is
//! missing the extractor skips its unknown-word rule.

use once_cell::sync::Lazy;
use std::collections::HashSet;
use std::path::Path;

pub(crate) const WORD_LIST_PATH: &str = "/usr/share/dict/words";

/// The loaded word list, split by case. Entries borrow from one leaked
/// buffer that lives for the whole process, so loading costs one read, one
/// pass and two sorts, with no per-word allocation.
pub(crate) struct Lexicon {
    /// Entries that start with a lowercase letter, lowercased and sorted.
    lower: Vec<&'static str>,
    /// Entries that start with a capital (proper nouns), lowercased and sorted.
    proper: Vec<&'static str>,
}

static LEXICON: Lazy<Option<Lexicon>> = Lazy::new(|| Lexicon::load(Path::new(WORD_LIST_PATH)));

/// The system word list, loaded on first use, or `None` when it is missing.
pub(crate) fn lexicon() -> Option<&'static Lexicon> {
    LEXICON.as_ref()
}

impl Lexicon {
    pub(crate) fn load(path: &Path) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        let text = String::from_utf8(bytes).ok()?;
        Self::from_text(text, 1000)
    }

    /// Builds a lexicon from newline-separated words. Entries that start with
    /// a capital go to the proper-noun list. The buffer is leaked once so the
    /// entries can borrow from it for the life of the process.
    fn from_text(mut text: String, min_entries: usize) -> Option<Self> {
        let capitalised: Vec<bool> = text
            .lines()
            .map(|line| {
                line.trim_start()
                    .starts_with(|c: char| c.is_ascii_uppercase())
            })
            .collect();
        text.make_ascii_lowercase();
        let text: &'static str = Box::leak(text.into_boxed_str());
        let mut lower = Vec::with_capacity(capitalised.len());
        let mut proper = Vec::with_capacity(capitalised.len() / 8);
        for (line, is_proper) in text.lines().zip(capitalised) {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if is_proper {
                proper.push(line);
            } else {
                lower.push(line);
            }
        }
        if lower.len() < min_entries {
            return None;
        }
        lower.sort_unstable();
        lower.dedup();
        proper.sort_unstable();
        proper.dedup();
        Some(Self { lower, proper })
    }

    /// A lexicon from an explicit word list, for tests.
    #[cfg(test)]
    pub(crate) fn from_words(words: &[&str]) -> Self {
        Self::from_text(words.join("\n"), 0).expect("no minimum")
    }

    /// Whether `word` (lowercase) is in the list as an ordinary word, with no
    /// suffix handling.
    pub(crate) fn has_lower(&self, word: &str) -> bool {
        self.lower.binary_search(&word).is_ok()
    }

    /// Whether `word` (lowercase) is in the list only as a proper noun.
    pub(crate) fn is_proper_only(&self, word: &str) -> bool {
        self.proper.binary_search(&word).is_ok() && !self.has_lower(word)
    }

    /// Whether `word` (lowercase) is a base word: in the list, or a modern
    /// word the list lacks.
    fn is_base(&self, word: &str) -> bool {
        self.has_lower(word) || is_modern(word)
    }

    /// Whether `word` (lowercase letters only) is ordinary English: a listed
    /// word, a modern everyday word, or either with a regular inflection or a
    /// common prefix.
    pub(crate) fn is_ordinary(&self, word: &str) -> bool {
        self.is_ordinary_depth(word, 2)
    }

    fn is_ordinary_depth(&self, word: &str, depth: u8) -> bool {
        if self.is_base(word) {
            return true;
        }
        if depth == 0 || word.len() < 4 {
            return false;
        }
        for (suffix, replacements) in SUFFIXES {
            let Some(stem) = word.strip_suffix(suffix) else {
                continue;
            };
            if stem.len() < 2 {
                continue;
            }
            for replacement in *replacements {
                let candidate = format!("{stem}{replacement}");
                if self.is_ordinary_depth(&candidate, depth - 1) {
                    return true;
                }
            }
            // Doubled final consonant: stopped, running, bigger. Compared as
            // characters, never bytes: the last two bytes of one multi-byte
            // character can be equal (Devanagari TA is e0 a4 a4), and cutting
            // between them panics.
            if matches!(*suffix, "ed" | "ing" | "er" | "est") {
                let mut tail = stem.chars().rev();
                if let (Some(last), Some(before)) = (tail.next(), tail.next()) {
                    if last == before
                        && last.is_ascii_lowercase()
                        && !"aeiou".contains(last)
                        && stem.chars().count() >= 3
                    {
                        // `last` is ASCII, so it is one byte long.
                        let undoubled = &stem[..stem.len() - last.len_utf8()];
                        if self.is_base(undoubled) {
                            return true;
                        }
                    }
                }
            }
        }
        for prefix in PREFIXES {
            if let Some(rest) = word.strip_prefix(prefix) {
                if rest.len() >= 4 && self.is_ordinary_depth(rest, depth - 1) {
                    return true;
                }
            }
        }
        false
    }
}

/// Suffix rules: strip the suffix, then try each replacement ending.
const SUFFIXES: &[(&str, &[&str])] = &[
    ("iness", &["y"]),
    ("ies", &["y"]),
    ("ied", &["y"]),
    ("ier", &["y"]),
    ("iest", &["y"]),
    ("ily", &["y"]),
    ("ally", &["", "al"]),
    ("ings", &["ing"]),
    ("ing", &["", "e"]),
    ("ers", &["er"]),
    ("ed", &["", "e"]),
    ("est", &["", "e"]),
    ("er", &["", "e"]),
    ("es", &["", "e"]),
    ("s", &[""]),
    ("ly", &["", "le"]),
    ("ness", &[""]),
    ("ments", &[""]),
    ("ment", &[""]),
    ("able", &["", "e"]),
    ("less", &[""]),
    ("ful", &[""]),
    ("ize", &["", "e"]),
    ("ise", &["", "e", "ize"]),
    ("ised", &["ize", "ise"]),
    ("ising", &["ize", "ise"]),
    ("isation", &["ize", "ization"]),
    ("ization", &["ize", ""]),
    ("ation", &["", "e", "ate"]),
    ("ability", &["able"]),
    ("ity", &["", "e"]),
    ("ish", &["", "e"]),
];

const PREFIXES: &[&str] = &[
    "un", "re", "pre", "non", "over", "under", "out", "mis", "dis", "sub", "super", "inter",
    "multi", "auto", "co", "de",
];

/// Everyday words that Webster's Second lacks, so the unknown-word rule does
/// not treat them as names. Lowercase, base forms (suffix rules add the rest).
const MODERN_WORDS: &[&str] = &[
    // everyday modern words
    "email",
    "online",
    "offline",
    "website",
    "webpage",
    "app",
    "internet",
    "download",
    "laptop",
    "smartphone",
    "podcast",
    "blog",
    "inbox",
    "username",
    "signup",
    "login",
    "logout",
    "timezone",
    "homepage",
    "workflow",
    "frontend",
    "backend",
    "config",
    "repo",
    "okay",
    "wifi",
    "emoji",
    "selfie",
    "livestream",
    "chatbot",
    "startup",
    "spreadsheet",
    "screenshot",
    "desktop",
    "toolbar",
    "sidebar",
    "dropdown",
    "checkbox",
    "popup",
    "tooltip",
    "filename",
    "hostname",
    "localhost",
    "plugin",
    "codebase",
    "timestamp",
    "metadata",
    "dataset",
    "database",
    "username",
    "password",
    "hashtag",
    "unsubscribe",
    "voicemail",
    "teammate",
    "onboarding",
    "offboarding",
    "roadmap",
    "standup",
    "kickoff",
    "followup",
    "touchpoint",
    "deadline",
    "website",
    "webinar",
    "ebook",
    "smartwatch",
    "bluetooth",
    "touchscreen",
    "keyboard",
    "trackpad",
    "airpods",
    "headphone",
    "earbud",
    "microphone",
    "webcam",
    "printer",
    "upload",
    "uploads",
    "browser",
    "cybersecurity",
    "malware",
    "spam",
    "phishing",
    "uptime",
    "downtime",
    "bandwidth",
    "workaround",
    "rollout",
    "rollback",
    "hotfix",
    "bugfix",
    "debug",
    "debugger",
    "refactor",
    "codegen",
    "runtime",
    "toolchain",
    "dependency",
    "namespace",
    "subfolder",
    "subdirectory",
    "filesystem",
    "pipeline",
    "middleware",
    "endpoint",
    "api",
    "async",
    "boolean",
    "enum",
    "struct",
    "bool",
    "const",
    "impl",
    "func",
    "var",
    "args",
    "arg",
    "param",
    "init",
    "utils",
    "util",
    "src",
    "lib",
    "tmp",
    "usr",
    "env",
    "docs",
    "deps",
    "readme",
    "todo",
    "fixme",
    "stdout",
    "stderr",
    "stdin",
    "println",
    "eprintln",
    "usize",
    "isize",
    "mut",
    "dyn",
    "pub",
    "fn",
    "elif",
    "def",
    "lambda",
    "kwargs",
    "typeof",
    "instanceof",
    "nullptr",
    "sizeof",
    "ifdef",
    "endif",
    "endfor",
    "printf",
    "sprintf",
    "malloc",
    "regex",
    "json",
    "yaml",
    "toml",
    "html",
    "css",
    "http",
    "https",
    "www",
    "url",
    "uri",
    "xml",
    "sql",
    "cli",
    "gui",
    "ui",
    "ux",
    "id",
    "ids",
    "uuid",
    "sudo",
    "mkdir",
    "chmod",
    "chown",
    "grep",
    "ssh",
    "cmd",
    "tsx",
    "jsx",
    "ts",
    "js",
    "md",
    "rs",
    "py",
    "sh",
    "txt",
    "pdf",
    "png",
    "jpg",
    "jpeg",
    "gif",
    "svg",
    "csv",
    "zip",
    "exe",
    "dll",
    "dmg",
    "app",
    "img",
    "dir",
    "dirs",
    "pwd",
    "repl",
    "lint",
    "linter",
    "prettier",
    "formatter",
    "autocomplete",
    "autocorrect",
    "autosave",
    "screensaver",
    "wallpaper",
    "notification",
    "unread",
    "subreddit",
    "username",
    "avatar",
    "dm",
    "dms",
    "gif",
    "meme",
    "vlog",
    "vlogger",
    "influencer",
    "fintech",
    "crypto",
    "nft",
    "esports",
    "gameplay",
    "multiplayer",
    "ok",
    "yeah",
    "yep",
    "nope",
    "gonna",
    "wanna",
    "gotta",
    "kinda",
    "sorta",
    "dunno",
    "haha",
    "hahaha",
    "lol",
    "lmao",
    "omg",
    "btw",
    "fyi",
    "imo",
    "imho",
    "tbh",
    "idk",
    "asap",
    "pls",
    "plz",
    "thx",
    "ty",
    "np",
    "ah",
    "uh",
    "um",
    "hmm",
    "huh",
    "wow",
    "hey",
    "hiya",
    "bye",
    "cya",
    "etc",
    "vs",
    "aka",
    "eg",
    "ie",
    "tbd",
    "eta",
    "faq",
    "diy",
    "rsvp",
    "ceo",
    "cto",
    "cfo",
    "hr",
    "pr",
    "pm",
    "am",
    "qa",
    "ai",
    "ml",
    "llm",
    "gpu",
    "cpu",
    "ram",
    "ssd",
    "usb",
    "os",
    "ios",
    "mac",
    "macbook",
    "iphone",
    "ipad",
    "app",
    "appstore",
    "playlist",
    "livestreaming",
    "streamer",
    "lockdown",
    "covid",
    "vax",
    "zoom",
    "facetime",
    "carpool",
    "rideshare",
    "airbnb",
    "uber",
    "lyft",
    "google",
    "googled",
    "youtube",
    "youtuber",
    "netflix",
    "amazon",
    "ebay",
    "paypal",
    "venmo",
    "whatsapp",
    "wechat",
    "linkedin",
    "instagram",
    "facebook",
    "twitter",
    "tiktok",
    "reddit",
    "gmail",
    "outlook",
    "skype",
    "dropbox",
    "wikipedia",
    "covid",
    "tv",
    "dvd",
    "cd",
    "pc",
    "doc",
    "docx",
    "xlsx",
    "pptx",
    "powerpoint",
    "excel",
    "spreadsheet",
    "calendar",
    "agenda",
    "recap",
    "brainstorm",
    "offsite",
    "onsite",
    "remote",
    "hybrid",
    "async",
    "sync",
    "fullstack",
    "devops",
    "sysadmin",
    "admin",
    "sandbox",
    "staging",
    "prod",
    "dev",
    "ops",
    "infra",
    "repo",
    "changelog",
    "commit",
    "unstaged",
    "rebase",
    "gitignore",
    "subcommand",
    "cron",
    "daemon",
    "makefile",
    "npm",
    "yarn",
    "pip",
    "brew",
    "apt",
    "cargo",
    "nodejs",
    "bun",
    "typescript",
    "javascript",
    "python",
    "swift",
    "java",
    "ruby",
    "php",
    "perl",
    "bash",
    "fish",
    "powershell",
    "vim",
    "vscode",
    "xcode",
    "chrome",
    "firefox",
    "safari",
    "edge",
    "linux",
    "ubuntu",
    "debian",
    "windows",
    "macos",
    "android",
    "unix",
    "posix",
    "utf",
    "ascii",
    "unicode",
    "emoji",
    "pixel",
    "retina",
    "hashmap",
    "hashset",
    "vec",
    "str",
    "len",
    "idx",
    "tmp",
    "ptr",
    "ref",
    "refs",
    "src",
    "dst",
    "buf",
    "cfg",
    "ctx",
    "msg",
    "req",
    "res",
    "resp",
    "err",
    "errs",
    "val",
    "vals",
    "num",
    "nums",
    "obj",
    "attr",
    "attrs",
    "elem",
    "prev",
    "curr",
    "lhs",
    "rhs",
    "fmt",
    "impls",
    "async",
    "await",
    "mutex",
    "rwlock",
    "atomics",
    "callback",
    "closure",
    "iterator",
    "iter",
    "enumerate",
    "tuple",
    "getter",
    "setter",
    "constructor",
    "destructor",
    "subclass",
    "superclass",
    "inline",
    "unsafe",
    "nullable",
    "readonly",
    "localhost",
    "auth",
    "oauth",
    "signin",
    "signout",
    "login",
    "logins",
    "webhook",
    "websocket",
    "jwt",
    "cors",
    "csrf",
    "dns",
    "ip",
    "tcp",
    "udp",
    "vpn",
    "ssl",
    "tls",
    "ssh",
    "ftp",
    "smtp",
    "imap",
    "teh",
    "rn",
    "irl",
    "tho",
    "ppl",
    "bc",
    "cuz",
    "abt",
    "msg",
    "msgs",
    "convo",
    "info",
    "sec",
    "mins",
    "hrs",
    "arr",
    "conn",
    "ngl",
    "smh",
    "ugh",
    "bro",
    "sus",
    "int",
    "uint",
    "nil",
    "cls",
    "rgb",
    "rgba",
    "hsl",
    "px",
    "rem",
    "vh",
    "vw",
    "kb",
    "mb",
    "gb",
    "ms",
    "fps",
    "dpi",
    "esc",
    "ctrl",
    "alt",
    "cmd",
    "shift",
    "del",
    "pgup",
    "pgdn",
    "lmk",
    "wfh",
    "ooo",
    "eod",
    "eow",
    "kpi",
    "okr",
    "roi",
    "b2b",
];

/// Words that are capitalised as proper nouns but carry nothing worth biasing
/// the recogniser toward: days, months, languages, nationalities, titles,
/// holidays.
const COMMON_PROPER: &[&str] = &[
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "english",
    "american",
    "british",
    "chinese",
    "european",
    "french",
    "german",
    "japanese",
    "spanish",
    "italian",
    "russian",
    "korean",
    "indian",
    "canadian",
    "australian",
    "african",
    "asian",
    "christmas",
    "easter",
    "god",
    "mr",
    "mrs",
    "ms",
    "dr",
    "jr",
    "sr",
    "st",
    "christian",
    "jewish",
    "muslim",
    "catholic",
    "latin",
    "greek",
    "roman",
    "america",
    "england",
    "europe",
    "china",
    "japan",
    "london",
    "paris",
    "california",
    "california",
    "york",
    "internet",
    "earth",
    "thanksgiving",
    "halloween",
    "bible",
];

/// Labels of windows, menus and log lines that are capitalised only because
/// they are labels, plus a few that Webster's lacks. Lowercase.
const UI_LABELS: &[&str] = &[
    "recent",
    "sidebar",
    "settings",
    "search",
    "home",
    "file",
    "edit",
    "view",
    "window",
    "help",
    "new",
    "open",
    "save",
    "close",
    "share",
    "more",
    "today",
    "yesterday",
    "tomorrow",
    "info",
    "debug",
    "error",
    "warn",
    "warning",
    "todo",
    "fixme",
    "note",
    "trace",
    "untitled",
    "inbox",
    "drafts",
    "sent",
    "archive",
    "trash",
    "reply",
    "forward",
    "cancel",
    "done",
    "back",
    "next",
    "previous",
    "menu",
    "toolbar",
    "explorer",
    "terminal",
    "console",
    "output",
    "problems",
    "preferences",
    "profile",
    "account",
    "logout",
    "login",
    "signin",
    "signout",
    "signup",
    "notifications",
    "messages",
    "bookmarks",
    "history",
    "downloads",
    "tabs",
    "reload",
    "refresh",
    "undo",
    "redo",
    "copy",
    "paste",
    "cut",
    "delete",
    "select",
    "find",
    "replace",
    "format",
    "insert",
    "tools",
    "selection",
    "navigate",
    "dropdown",
    "submit",
    "ok",
    "yes",
    "no",
    "apply",
    "reset",
    "filter",
    "sort",
    "loading",
    "untracked",
    "modified",
    "staged",
    "changes",
    "unread",
    "starred",
    "pinned",
    "mentions",
    "threads",
    "channels",
    "direct",
    "online",
    "offline",
    "away",
    "active",
    "typing",
    "edited",
    "deleted",
    "readme",
    "license",
    "changelog",
    "index",
    "main",
    "mod",
    "lib",
    "src",
    "test",
    "tests",
    "docs",
    "document",
];

/// Short ordinary words that also look like acronyms when written in capitals.
const SHORT_CAPS_WORDS: &[&str] = &[
    "a", "i", "am", "pm", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if", "in", "is",
    "it", "me", "my", "no", "of", "oh", "ok", "on", "or", "so", "to", "up", "us", "we", "ya",
    "all", "and", "any", "are", "ask", "bad", "big", "but", "can", "day", "did", "end", "for",
    "get", "got", "had", "has", "her", "him", "his", "how", "its", "let", "lol", "may", "new",
    "not", "now", "off", "old", "one", "our", "out", "own", "put", "say", "see", "she", "the",
    "too", "top", "two", "use", "was", "way", "who", "why", "yes", "yet", "you", "omg", "wtf",
    "btw", "fyi", "asap", "info", "todo", "fixme", "note", "warn", "debug", "error", "trace",
];

fn set(list: &'static [&'static str]) -> HashSet<&'static str> {
    list.iter().copied().collect()
}

static MODERN: Lazy<HashSet<&'static str>> = Lazy::new(|| set(MODERN_WORDS));
static PROPER_STOP: Lazy<HashSet<&'static str>> = Lazy::new(|| set(COMMON_PROPER));
static LABELS: Lazy<HashSet<&'static str>> = Lazy::new(|| set(UI_LABELS));
static SHORT_CAPS: Lazy<HashSet<&'static str>> = Lazy::new(|| set(SHORT_CAPS_WORDS));

/// Whether `word` (lowercase) is an everyday word Webster's lacks.
pub(crate) fn is_modern(word: &str) -> bool {
    MODERN.contains(word)
}

/// Whether `word` (lowercase) is a common proper noun not worth sending.
pub(crate) fn is_common_proper(word: &str) -> bool {
    PROPER_STOP.contains(word)
}

/// Whether `word` (lowercase) is a window, menu or log label.
pub(crate) fn is_ui_label(word: &str) -> bool {
    LABELS.contains(word)
}

/// Whether `word` (lowercase) is a short ordinary word, even in capitals.
pub(crate) fn is_short_caps_word(word: &str) -> bool {
    SHORT_CAPS.contains(word)
}
