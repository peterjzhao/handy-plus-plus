"""Term lists for training samples, shaped like what the app sends at run time.

The app puts the on-screen terms in the system message, joined by single spaces, at most 40, best
first (`encode_system_context` in transcribe.cpp). Each training sample gets such a list:

- true terms: the rare words of what was said (names, identifiers, words with digits, acronyms,
  words rare in the whole corpus), spelled as in the training target. Each is left out of the list
  with probability --omit (0.30), so the model has to listen rather than copy the screen;
- sound-alike decoys: for each true term, with probability --decoy (0.6), a word that sounds like
  it but was not said (a same-sounding rare word from the corpus, else a respelling such as
  Jev/Jeff, Colab/Kolab, H100/A100);
- unrelated terms: rare words from other sessions and a built-in list of screen words;
- about --empty (0.15) of samples get an empty list.

List length: 60% of non-empty lists have 25 to 40 terms, the rest 3 to 24, never fewer than the
true and decoy terms. Order: each listed true term lands in the first 10 places with probability
0.7, anywhere otherwise (the app ranks best first, and a short list's early words win: arXiv
2608.05759). Decoys and unrelated words never appear in what was said or in the target.

Runs anywhere (standard library). Inputs:
  --manifest manifest.jsonl   from prepare_corpora.py: id, kind, verbatim, target (clean and
                              no-speech items), session
  --rewrites rewrites.jsonl   from teacher.py: id, rewrite (error lines are skipped)
Output --out terms.jsonl: {"id", "terms": [...], "prompt": "<terms joined by spaces>", "true": [...],
"listed_true": [...], "omitted": [...], "decoys": [...]} for every item with a target.

    python3 training/data/make_terms.py --manifest M --rewrites R --out terms.jsonl [--seed 7]
"""

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter

MAX_TERMS = 40
MAX_TRUE = 6

# Screen words that could sit on anyone's screen: apps, people, code, files.
SCREEN_WORDS = """
Priya Raghunathan Okonkwo Nguyen Siobhan Bartholomew Yusuf Haddad Ingrid Kowalczyk Matteo Esposito
Aoife Brennan Tobias Lindqvist Chidi Anozie Rafael Quiroga Svetlana Dmitri Oyelaran Keanu Beatriz
Henrik Marguerite Anneliese Oluwaseun Florian Gruber Kubernetes PostgreSQL Supabase Vercel Tauri
Zustand Prisma Terraform Grafana Kafka Redis Elasticsearch Figma Linear Notion Jira Confluence
Datadog Sentry PagerDuty useEffect useState handleSubmit fetchUserProfile parseISODate
TranscriptionManager AudioRecorder send_transcription_input tray_enabled noticeStore settingsStore
package.json tsconfig.json Cargo.toml README.md CHANGELOG.md docker-compose.yml vite.config.ts
kubectl rustup clippy pnpm bunx pytest ruff mypy uvicorn gunicorn OAuth2 JWT gRPC WebSocket GraphQL
CORS Qwen3-ASR Whisper Parakeet SenseVoice Moonshine GGUF GGML CoreML Metal Vulkan INC-4821
PR-1193 SEV-2 v2.14.3 rc1 Mapbox Stripe Twilio SendGrid Auth0 Okta Cloudflare Netlify Heroku
HuggingFace PyTorch TensorFlow ONNX McAllister O'Sullivan VanderMeer Slack Zoom Calendly Loom
""".split()

COMMON = set("""
the be to of and a in that have i it for not on with he as you do at this but his by from they we
say her she or an will my one all would there their what so up out if about who get which go me
when make can like time no just him know take people into year your good some could them see other
than then now look only come its over think also back after use two how our work first well way
even new want because any these give day most us is are was were been has had did said yeah okay
yes right really thing things going gonna mean um uh well actually basically maybe probably
""".split())

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.'+/-]*[A-Za-z0-9+]|[A-Za-z0-9]")
_SENT_START_RE = re.compile(r"(?:^|[.!?。！？]\s+|[\"“(]\s*)$")


def tokens(text):
    """Latin tokens of text with their start offsets (CJK is never a term)."""
    return [(m.group(0), m.start()) for m in _TOKEN_RE.finditer(text or "")]


def word_set(text):
    """Lower-cased words and their pieces, for 'was this said' tests."""
    out = set()
    for t, _ in tokens(text):
        tl = t.lower()
        out.add(tl)
        out.update(p for p in re.split(r"[_.'+/-]", tl) if p)
    return out


def shape_rare(tok, at_sentence_start):
    """Words whose shape marks them as names or identifiers."""
    if re.search(r"\d", tok) and re.search(r"[A-Za-z]", tok):
        return True
    if "_" in tok or re.search(r"[a-z][A-Z]", tok) or re.search(r"\w\.\w", tok):
        return True
    if len(tok) >= 2 and tok.isupper() and tok.isalpha() and tok not in ("I", "OK", "AM", "PM"):
        return True
    if tok[0].isupper() and not at_sentence_start and tok.lower() not in COMMON and tok.isalpha() \
            and len(tok) >= 3:
        return True
    return False


def all_caps_text(text):
    letters = [c for c in text if c.isalpha() and c.isascii()]
    return bool(letters) and sum(c.isupper() for c in letters) > 0.9 * len(letters)


def doc_freq(texts):
    df = Counter()
    for t in texts:
        df.update({w.lower() for w, _ in tokens(t)})
    return df


def candidates(target, verbatim, df, rare_df):
    """True terms of one sample, best first: shape-marked first, then by corpus rarity."""
    said = word_set(verbatim)
    caps = all_caps_text(target)
    seen, scored = set(), []
    for tok, pos in tokens(target):
        tok = tok.strip(".'")
        if len(tok) < 2 or tok.lower() in seen or tok.lower() in COMMON:
            continue
        if tok.lower() not in said and not all(p in said for p in re.split(r"[_.'+/-]", tok.lower()) if p):
            continue
        start = bool(_SENT_START_RE.search(target[:pos]))
        shaped = (not caps) and shape_rare(tok, start)
        rare = df.get(tok.lower(), 0) <= rare_df and len(tok) >= 5 and tok.isalpha()
        if shaped or rare:
            seen.add(tok.lower())
            scored.append((0 if shaped else 1, df.get(tok.lower(), 0), pos, tok))
    scored.sort()
    return [s[3] for s in scored[:MAX_TRUE]]


# --- sound-alikes -------------------------------------------------------------------

_RESPELL = [("ph", "f"), ("f", "ph"), ("ck", "k"), ("c", "k"), ("k", "c"), ("v", "f"), ("f", "v"),
            ("ee", "ea"), ("ea", "ee"), ("y", "i"), ("i", "y"), ("s", "z"), ("z", "s"), ("x", "ks"),
            ("qu", "kw"), ("ll", "l"), ("l", "ll"), ("tion", "shun"), ("ou", "ow"), ("ai", "ay"),
            ("oo", "u"), ("g", "j"), ("j", "g"), ("t", "d"), ("d", "t"), ("b", "p"), ("p", "b"),
            ("m", "n"), ("n", "m"), ("ie", "y"), ("er", "or")]


def phonetic_key(word):
    """A coarse sound key (Soundex-like on the consonant skeleton)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    groups = {"bfpv": "1", "cgjkqsxz": "2", "dt": "3", "l": "4", "mn": "5", "r": "6"}
    code = w[0]
    last = ""
    for ch in w[1:]:
        d = next((v for k, v in groups.items() if ch in k), "")
        if d and d != last:
            code += d
        last = d
    return (code + "000")[:4]


def match_case(src, out):
    if src.isupper():
        return out.upper()
    if src[:1].isupper():
        return out[:1].upper() + out[1:]
    return out


def respellings(term):
    """Plausible sound-alike spellings of a term (Jev to Jeff, H100 to A100)."""
    out = []
    if re.search(r"\d", term):
        for i, ch in enumerate(term):
            if ch.isdigit():
                for d in "0123456789":
                    if d != ch:
                        out.append(term[:i] + d + term[i + 1:])
                break
        if term[0].isalpha():
            for c in "ABCHM" if term[0].isupper() else "abchm":
                if c != term[0]:
                    out.append(c + term[1:])
        return out
    low = term.lower()
    for a, b in _RESPELL:
        i = low.find(a)
        while i != -1:
            out.append(match_case(term, low[:i] + b + low[i + len(a):]))
            i = low.find(a, i + 1)
    if low.endswith("e"):
        out.append(match_case(term, low[:-1]))
    else:
        out.append(match_case(term, low + "e"))
    if low.endswith("v"):
        out.append(match_case(term, low[:-1] + "ff"))
    return [o for o in out if o.lower() != low]


class Pools(object):
    """Rare words of the whole set, by session and by sound key."""

    def __init__(self, per_item_terms, sessions):
        self.by_key = {}
        self.unrelated = []
        seen = set()
        for item_id, terms in per_item_terms.items():
            for t in terms:
                k = t.lower()
                if k in seen:
                    continue
                seen.add(k)
                self.unrelated.append((sessions.get(item_id), t))
                self.by_key.setdefault(phonetic_key(t), []).append(t)
        for w in SCREEN_WORDS:
            if w.lower() not in seen:
                seen.add(w.lower())
                self.unrelated.append((None, w))
                self.by_key.setdefault(phonetic_key(w), []).append(w)


def item_rng(seed, item_id):
    h = hashlib.sha256(("%s|%s" % (seed, item_id)).encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def make_list(rng, true_terms, text_words, pools, session, p_empty=0.15, p_omit=0.30, p_decoy=0.6):
    """One sample's list. text_words: lower-cased words of what was said and of the target."""
    rec = {"terms": [], "true": list(true_terms), "listed_true": [], "omitted": [], "decoys": []}
    if rng.random() < p_empty:
        rec["omitted"] = list(true_terms)
        rec["empty"] = True
        return rec
    rec["empty"] = False
    used = {t.lower() for t in true_terms}

    def fresh(w):
        wl = w.lower()
        parts = [p for p in re.split(r"[_.'+/-]", wl) if p]
        return wl not in used and wl not in text_words and not (parts and all(p in text_words for p in parts))

    listed, decoys = [], []
    for t in true_terms:
        if rng.random() < p_omit:
            rec["omitted"].append(t)
        else:
            listed.append(t)
        if rng.random() < p_decoy:
            pool = [w for w in pools.by_key.get(phonetic_key(t), []) if fresh(w)]
            options = pool or [w for w in respellings(t) if fresh(w)]
            if options:
                d = rng.choice(sorted(options))
                decoys.append(d)
                used.add(d.lower())
    rec["listed_true"] = listed
    rec["decoys"] = decoys
    need = len(listed) + len(decoys)
    if rng.random() < 0.6:
        n = rng.randint(25, MAX_TERMS)
    else:
        n = rng.randint(3, 24)
    n = max(n, need, 1)
    n = min(n, MAX_TERMS)
    others = []
    tries = 0
    while len(others) < n - need and tries < 20 * MAX_TERMS:
        tries += 1
        sess, w = pools.unrelated[rng.randrange(len(pools.unrelated))]
        if sess is not None and sess == session:
            continue
        if fresh(w):
            others.append(w)
            used.add(w.lower())
    rest = decoys + others
    rng.shuffle(rest)
    out = list(rest)
    for t in listed:
        pos = rng.randrange(0, min(10, len(out) + 1)) if rng.random() < 0.7 else rng.randrange(0, len(out) + 1)
        out.insert(pos, t)
    rec["terms"] = out[:MAX_TERMS]
    return rec


def prompt_string(terms):
    return " ".join(" ".join(t.split()) for t in terms)


def targets(manifest, rewrites):
    """{id: (verbatim, target)} for every item that has a usable target."""
    out = {}
    for m in manifest:
        kind = m.get("kind")
        if kind == "nospeech":
            out[m["id"]] = ("", "")
        elif kind == "clean":
            out[m["id"]] = (m["verbatim"], m["target"])
        else:
            r = rewrites.get(m["id"])
            if r is not None and not r.get("error") and isinstance(r.get("rewrite"), str):
                out[m["id"]] = (m["verbatim"], r["rewrite"])
    return out


def build(manifest, rewrites, seed=7, p_empty=0.15, p_omit=0.30, p_decoy=0.6, rare_df=None):
    tg = targets(manifest, rewrites)
    sessions = {m["id"]: m.get("session") for m in manifest}
    df = doc_freq(t for _v, t in tg.values())
    if rare_df is None:
        rare_df = max(3, int(0.0005 * len(tg)))
    true = {i: candidates(t, v, df, rare_df) for i, (v, t) in tg.items()}
    pools = Pools(true, sessions)
    out = []
    for m in manifest:
        if m["id"] not in tg:
            continue
        v, t = tg[m["id"]]
        rng = item_rng(seed, m["id"])
        rec = make_list(rng, true[m["id"]], word_set(v) | word_set(t), pools, sessions.get(m["id"]),
                        p_empty, p_omit, p_decoy)
        rec["id"] = m["id"]
        rec["prompt"] = prompt_string(rec["terms"])
        out.append(rec)
    return out


def summary(recs):
    n = len(recs)
    empty = sum(1 for r in recs if r["empty"])
    true_in_nonempty = sum(len(r["true"]) for r in recs if not r["empty"])
    omitted = sum(len(r["omitted"]) for r in recs if not r["empty"])
    lens = [len(r["terms"]) for r in recs if not r["empty"]]
    return {
        "items": n, "empty_lists": empty, "empty_share": round(empty / float(n), 4) if n else 0,
        "items_with_true_terms": sum(1 for r in recs if r["true"]),
        "true_terms_in_nonempty_lists": true_in_nonempty,
        "omitted_share": round(omitted / float(true_in_nonempty), 4) if true_in_nonempty else 0,
        "decoys": sum(len(r["decoys"]) for r in recs),
        "mean_len_nonempty": round(sum(lens) / float(len(lens)), 2) if lens else 0,
        "max_len": max(lens) if lens else 0,
    }


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description="term lists for training samples")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--rewrites", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--empty", type=float, default=0.15)
    ap.add_argument("--omit", type=float, default=0.30)
    ap.add_argument("--decoy", type=float, default=0.6)
    a = ap.parse_args(argv)
    manifest = read_jsonl(a.manifest)
    rewrites = {r["id"]: r for r in read_jsonl(a.rewrites)}
    recs = build(manifest, rewrites, a.seed, a.empty, a.omit, a.decoy)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary(recs)))


if __name__ == "__main__":
    sys.exit(main())
