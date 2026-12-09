"""Shared pieces for the Claude-agent teacher: chunk files, chunk checks, rewrite checks.

The rewrite checks are teacher.py's own (parse_reply for the format, check_rewrite for empty,
language, numbers, terms and length), imported, not copied. Nothing here prints transcript or
rewrite text.
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)  # training/data
REPO = os.path.dirname(os.path.dirname(DATA))
if DATA not in sys.path:
    sys.path.insert(0, DATA)

import teacher  # noqa: E402  (training/data/teacher.py; it puts eval/ on sys.path)

MODEL = "claude-agent"
CHUNK_RE = r"-(\d{4,})\.in\.jsonl$"
RETRY_RE = r"-retry-(\d{4,})\.in\.jsonl$"

# Reasons a chunk as a whole, or one line of it, is not usable. Item content reasons are the
# prefix teacher.check_rewrite / parse_reply put before the colon: format, empty, language,
# numbers, terms, length.
STRUCTURAL = ("missing_out_file", "missing_id", "invalid_json", "reordered", "duplicate_id")


def key(i):
    """Ids compare as text, so 7 and "7" are the same line."""
    return str(i)


def out_path(in_path):
    if not in_path.endswith(".in.jsonl"):
        raise ValueError("not a chunk file: %s" % os.path.basename(in_path))
    return in_path[:-len(".in.jsonl")] + ".out.jsonl"


def read_rows(path):
    """JSON lines of an input file; errors name the line, never its text."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                raise SystemExit("%s: line %d is not JSON" % (path, n))
            if not isinstance(r, dict) or "id" not in r or not isinstance(r.get("verbatim"), str):
                raise SystemExit("%s: line %d needs an id and a verbatim string" % (path, n))
            try:
                teacher.term_list(r.get("terms"))
            except (ValueError, TypeError, AttributeError):
                raise SystemExit("%s: line %d has bad terms" % (path, n))
            rows.append(r)
    return rows


def unique_or_exit(rows, path):
    seen = set()
    for n, r in enumerate(rows, 1):
        k = key(r["id"])
        if k in seen:
            raise SystemExit("%s: row %d repeats an id" % (path, n))
        seen.add(k)


def chunk_row(r):
    terms = r.get("terms")
    return {"id": r["id"], "verbatim": r["verbatim"], "terms": "" if terms is None else terms}


def dumps_lines(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def write_if_changed(path, text):
    """Write text unless the file already holds exactly it. True if written."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            if f.read() == text:
                return False
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)
    return True


def item_problems(verbatim, terms, rewrite):
    """teacher.py's checks on one rewrite: [] means usable as a training target."""
    if not isinstance(rewrite, str):
        return ["no_rewrite: rewrite is not a string"]
    try:
        # the agent writes the bare text; wrap it so parse_reply's format checks apply as is
        inner = teacher.parse_reply("<rewrite>%s</rewrite>" % rewrite)
    except teacher.ReplyError as e:
        return [str(e)]
    return teacher.check_rewrite(verbatim, terms, inner)


# --- normaliser: mechanical slips from clips cut out of longer talk ------------------

NORMALISE_RULES = ("spaces", "final_punctuation", "capital")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
# a comma, enumeration comma, dash or ellipsis at the end (with any spaces around them)
_TRAILING_MARK_RE = re.compile(r"(?:[,，、\-—–…]|\.{2,}|\s)+$")
_TERMINAL = ".?!。？！"
_CLOSERS = "\"'”’)]}）】」』》"
# space before a mark that ends a clause; a Latin mark only when it is followed by a space, the
# end or a closer, so ".env" and ":8080" keep their space
_SPACE_BEFORE_RE = re.compile(r"[ \t]+(?=[，。、；：？！]|[,;:?!.](?:\s|$|[\"'”’)\]}]))")
# lowercase command names that stay lowercase at the start of a rewrite (no ordinary English
# words such as make, find or cat)
LOWERCASE_COMMANDS = {
    "npm", "npx", "pnpm", "yarn", "bun", "bunx", "git", "gh", "cd", "ls", "pip", "pip3", "pipx",
    "sudo", "curl", "wget", "brew", "cargo", "rustc", "rustup", "python", "python3", "node",
    "deno", "ssh", "scp", "rsync", "rm", "mv", "cp", "mkdir", "rmdir", "chmod", "chown", "grep",
    "rg", "sed", "awk", "docker", "kubectl", "vim", "nvim", "ffmpeg", "adb", "xcrun",
    "xcodebuild", "uv", "uvx", "conda", "tmux", "jq", "pytest", "tsc", "vite", "eslint",
    "prettier", "vercel", "supabase", "ollama", "codex", "claude", "zsh", "bash", "ps", "df",
    "du", "pwd", "nano", "javac", "gcc", "clang", "cmake",
}


def _last_word_char(text):
    for ch in reversed(text):
        if ch.isalnum() or _CJK_RE.match(ch):
            return ch
    return ""


def _keeps_lowercase(token):
    """An identifier or a name written in lower case: leave its first letter alone."""
    t = token.rstrip(".,;:!?…，。、；：？！\"'”’)]}")
    if not t:
        return False
    if any(c.isdigit() for c in t) or any(c in "_./" for c in t):
        return True
    if any(c.isupper() for c in t[1:]):
        return True  # iPhone, eBay, macOS
    return t.lower() in LOWERCASE_COMMANDS


def normalise(rewrite):
    """(text, rules that changed it) for one rewrite; anything not a string is returned as is."""
    if not isinstance(rewrite, str):
        return rewrite, []
    changed = []
    t = re.sub(r"[ \t]{2,}", " ", rewrite)
    t = _SPACE_BEFORE_RE.sub("", t).strip(" \t")
    if t != rewrite:
        changed.append("spaces")
    if t:
        u = _TRAILING_MARK_RE.sub("", t)
        if u and u[-1] not in _TERMINAL and u[-1] not in _CLOSERS:
            last = _last_word_char(u)
            if last and u[-1] == last:
                u = u + ("。" if _CJK_RE.match(last) else ".")
        if not u:
            u = t  # nothing but marks: leave it for the checks to reject
        if u != t:
            t = u
            changed.append("final_punctuation")
    if t and "a" <= t[0] <= "z" and not _keeps_lowercase(t.split()[0]):
        t = t[0].upper() + t[1:]
        changed.append("capital")
    return t, changed


def reason_of(problem):
    return problem.split(":", 1)[0].strip()


def check_chunk(in_rows, out_file):
    """Check an out file against its in rows.

    Returns (results, stats). results: {key(id): (rewrite or None, reason or None)} for every in
    row, reason None meaning the line passed. stats: counts for the chunk, and "structural_ok",
    True when the out file is there, is JSON, and has every id once in order (item content may
    still fail).
    """
    in_keys = [key(r["id"]) for r in in_rows]
    stats = {"missing_out_file": 0, "invalid_json_lines": 0, "extra_ids": 0, "reordered": 0,
             "structural_ok": False, "normalised": {r: 0 for r in NORMALISE_RULES}}
    if not os.path.exists(out_file):
        stats["missing_out_file"] = 1
        return {k: (None, "missing_out_file") for k in in_keys}, stats
    got, order, dups = {}, [], set()
    want = set(in_keys)
    with open(out_file, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except ValueError:
                stats["invalid_json_lines"] += 1
                continue
            if not isinstance(o, dict) or "id" not in o:
                stats["invalid_json_lines"] += 1
                continue
            k = key(o["id"])
            if k not in want:
                stats["extra_ids"] += 1
                continue
            if k in got:
                dups.add(k)
                continue
            got[k] = o.get("rewrite")
            order.append(k)
    pos = {k: i for i, k in enumerate(in_keys)}
    idx = [pos[k] for k in order]
    if idx != sorted(idx):
        # the agent lost its place: no line of this chunk can be trusted to match its id
        stats["reordered"] = 1
        return {k: (None, "reordered") for k in in_keys}, stats
    results = {}
    for r in in_rows:
        k = key(r["id"])
        if k in dups:
            results[k] = (None, "duplicate_id")
        elif k not in got:
            results[k] = (None, "invalid_json" if stats["invalid_json_lines"] else "missing_id")
        else:
            rw, rules = normalise(got[k])
            for rule in rules:
                stats["normalised"][rule] += 1
            probs = item_problems(r["verbatim"], r.get("terms"), rw)
            if probs:
                results[k] = (None, reason_of(probs[0]))
            else:
                results[k] = (rw.strip(), None)
    stats["structural_ok"] = (not dups and len(got) == len(in_keys)
                              and not stats["invalid_json_lines"])
    return results, stats


def list_chunks(folder, corpus, pattern):
    """[(number, absolute in path)] for the corpus's chunk files matching pattern, sorted."""
    rx = re.compile("^" + re.escape(corpus) + pattern)
    out = []
    if not os.path.isdir(folder):
        return out
    for name in os.listdir(folder):
        m = rx.match(name)
        if m:
            out.append((int(m.group(1)), os.path.join(os.path.abspath(folder), name)))
    return sorted(out)


def write_shards(folder, prefix, in_paths, per_agent):
    """Rewrite <prefix>-shard-KK.txt files listing in_paths, per_agent to a file. Old shard files
    of the same prefix are removed first. Returns the shard paths."""
    rx = re.compile("^" + re.escape(prefix) + r"-shard-\d+\.txt$")
    for name in os.listdir(folder):
        if rx.match(name):
            os.remove(os.path.join(folder, name))
    shards = []
    for s in range(0, len(in_paths), per_agent):
        p = os.path.join(os.path.abspath(folder), "%s-shard-%02d.txt" % (prefix, s // per_agent))
        write_if_changed(p, "".join(x + "\n" for x in in_paths[s:s + per_agent]))
        shards.append(p)
    return shards
