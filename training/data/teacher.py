"""Teacher: word-for-word transcript (plus screen terms) in, the rewrite to paste out.

Talks to any OpenAI-compatible chat endpoint (vLLM or a llama.cpp server on the VM). Standard library
only, so it runs anywhere the repo is checked out; `eval/` must sit next to `training/` (it imports
`eval/strict.py` and `eval/textnorm.py` for the checks).

    # rewrite a corpus
    python3 training/data/teacher.py --in teacher_in.jsonl --out rewrites.jsonl \
        --base-url http://127.0.0.1:8000/v1 --model NAME --concurrency 16 [--resume]

    # check the teacher on the 12 held-out approved pairs: prints counts only
    python3 training/data/teacher.py --check-heldout --base-url ... --model NAME

Input lines: {"id", "verbatim", "terms"}; terms is a list or a space-joined string, may be empty.
Output lines: {"id", "rewrite", "prompt_sha", "model"} or, when no valid reply came back after the
retries, {"id", "rewrite": null, "error": "<reason>", ...}. build_jsonl.py drops error lines.

Every reply must be exactly `<rewrite>...</rewrite>` (an empty leading <think></think> block is
tolerated) and must pass these checks, or it is retried once with the reason, then recorded as an
error:
  format: one rewrite tag pair, nothing outside it, one line, no list or heading lines, no
          "Here is" style preamble inside;
  empty:  empty in gives empty out without a call; empty out for non-empty in only when the
          input is nothing but fillers;
  language: eval/strict.language_check (never translate);
  numbers: eval/strict.number_check finds no number said outside a spoken correction missing;
  terms:  eval/strict.term_check: every listed term that was said is spelled as listed, and no
          listed term that was not said is inserted (a mishearing fixed to a listed sound-alike,
          "collab" to Colab, counts as an insertion: corpus transcripts go in with no terms, so
          this only bites on hand-made inputs);
  length: not longer than the transcript (eval/textnorm.size) plus 2 words.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
EVAL = os.path.join(REPO, "eval")
if EVAL not in sys.path:
    sys.path.insert(0, EVAL)

import data as eval_data  # noqa: E402  (eval/data.py)
import strict  # noqa: E402  (eval/strict.py)
import textnorm as tn  # noqa: E402  (eval/textnorm.py)

PROMPT_PATH = os.path.join(HERE, "teacher_prompt.md")
HELDOUT_PATH = os.path.join(HERE, "teacher_heldout.json")
START, END = "<!-- PROMPT START -->", "<!-- PROMPT END -->"


class ReplyError(ValueError):
    """A reply that does not meet the strict format or the checks."""


# --- prompt ------------------------------------------------------------------

def load_prompt(path=PROMPT_PATH):
    text = open(path, encoding="utf-8").read()
    if text.count(START) != 1 or text.count(END) != 1:
        raise ValueError("%s: needs exactly one %s and one %s" % (path, START, END))
    body = text.split(START, 1)[1].split(END, 1)[0].strip()
    if not body:
        raise ValueError("%s: empty prompt" % path)
    return body


def prompt_sha(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


def prompt_examples(prompt):
    """(terms, transcript, rewrite) for each worked example in the prompt."""
    rx = re.compile(r"<terms>(.*?)</terms>\n<transcript>(.*?)</transcript>\n<rewrite>(.*?)</rewrite>")
    return rx.findall(prompt)


def term_list(terms):
    if terms is None:
        return []
    if isinstance(terms, str):
        return terms.split()
    out = []
    for t in terms:
        if not isinstance(t, str):
            raise ValueError("terms must be strings")
        if t.strip():
            out.append(" ".join(t.split()))
    return out


def user_message(verbatim, terms):
    return "<terms>%s</terms>\n<transcript>%s</transcript>" % (
        " ".join(term_list(terms)), " ".join((verbatim or "").split()))


def messages(prompt, verbatim, terms):
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": user_message(verbatim, terms)}]


# --- reply parsing and checks --------------------------------------------------

_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.S)
_REWRITE_RE = re.compile(r"^\s*<rewrite>(.*?)</rewrite>\s*$", re.S)
_PREAMBLE_RE = re.compile(r"^(here is|here's|sure|rewrite\s*:|rewritten\s*:|output\s*:|okay, here)", re.I)
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*#]|\d+[.)])\s")
_FILLER_ONLY = {"um", "uh", "uhm", "umm", "hmm", "mm", "mhm", "ah", "er", "erm", "oh", "eh",
                "like", "so", "okay", "ok", "yeah", "well", "you", "know", "嗯", "呃", "啊", "哦",
                "那个", "就是", "然后"}


def parse_reply(raw):
    """The rewrite inside a strict reply, or ReplyError."""
    if raw is None:
        raise ReplyError("no content")
    text = _THINK_RE.sub("", raw, count=1)
    if "<think>" in text or "</think>" in text:
        raise ReplyError("format: thinking left in reply")
    if text.count("<rewrite>") != 1 or text.count("</rewrite>") != 1:
        raise ReplyError("format: need exactly one <rewrite>...</rewrite>")
    m = _REWRITE_RE.match(text)
    if not m:
        raise ReplyError("format: text outside <rewrite>")
    inner = m.group(1).strip()
    if "\n" in inner:
        raise ReplyError("format: line break in rewrite")
    if _PREAMBLE_RE.match(inner):
        raise ReplyError("format: commentary in rewrite")
    if _LIST_LINE_RE.match(inner):
        raise ReplyError("format: list or heading")
    if "<" in inner and re.search(r"</?(rewrite|terms|transcript)>", inner):
        raise ReplyError("format: nested tag")
    return inner


def filler_only(verbatim):
    words = re.findall(r"[A-Za-z']+|[㐀-鿿]+", (verbatim or "").lower())
    if not words:
        return True
    return all(w in _FILLER_ONLY or all(ch in "嗯呃啊哦" for ch in w) for w in words)


def check_rewrite(verbatim, terms, rewrite):
    """Problems with a parsed rewrite; [] means usable as a training target."""
    terms = term_list(terms)
    problems = []
    if tn.is_blank(verbatim):
        return [] if tn.is_blank(rewrite) else ["empty: text for empty input"]
    if tn.is_blank(rewrite):
        return [] if filler_only(verbatim) else ["empty: no text for speech"]
    if not strict.language_check(verbatim, rewrite):
        problems.append("language: script mix changed")
    nums = strict.number_check(verbatim, rewrite)
    if nums["missing"]:
        problems.append("numbers: missing %s" % ", ".join(nums["missing"]))
    tc = strict.term_check(verbatim, terms, rewrite)
    if tc["wrong"]:
        problems.append("terms: not spelled as listed %s" % ", ".join(tc["wrong"]))
    if tc["inserted"]:
        problems.append("terms: inserted %s" % ", ".join(tc["inserted"]))
    if tn.size(rewrite) > tn.size(verbatim) + 2:
        problems.append("length: longer than the transcript")
    return problems


# --- endpoint -------------------------------------------------------------------

class Client(object):
    def __init__(self, base_url, model, api_key=None, max_tokens=512, timeout=180,
                 no_think_kwarg=True, seed=0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.no_think_kwarg = no_think_kwarg
        self.seed = seed

    def body(self, msgs):
        b = {"model": self.model, "messages": msgs, "temperature": 0, "top_p": 1,
             "max_tokens": self.max_tokens, "seed": self.seed, "stream": False}
        if self.no_think_kwarg:
            # vLLM and llama.cpp both read this; it turns Qwen3-style thinking off.
            b["chat_template_kwargs"] = {"enable_thinking": False}
        return b

    def complete(self, msgs, tries=4):
        data = json.dumps(self.body(msgs)).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        last = None
        for attempt in range(tries):
            try:
                req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    j = json.loads(r.read().decode("utf-8"))
                choice = j["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise ReplyError("format: cut off at max_tokens")
                return choice["message"].get("content")
            except ReplyError:
                raise
            except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
                last = e
                time.sleep(min(30, 2 ** attempt))
        raise RuntimeError("endpoint failed: %r" % (last,))


def rewrite_one(client, prompt, verbatim, terms):
    """(rewrite, None) or (None, reason). Empty input never calls the model."""
    if tn.is_blank(verbatim):
        return "", None
    msgs = messages(prompt, verbatim, terms)
    reason = None
    for attempt in range(2):
        raw = None
        try:
            raw = client.complete(msgs)
            out = parse_reply(raw)
            problems = check_rewrite(verbatim, terms, out)
            if not problems:
                return out, None
            reason = "; ".join(problems)
        except ReplyError as e:
            reason = str(e)
        if attempt == 0:
            msgs = msgs + [{"role": "assistant", "content": raw or ""},
                           {"role": "user", "content": "That reply is not usable (%s). Follow the rules "
                            "and reply again with only <rewrite>...</rewrite>." % reason}]
    return None, reason


# --- files ----------------------------------------------------------------------

def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    raise SystemExit("%s: line %d is not JSON" % (path, n))
    return rows


def validate_input(rows):
    seen = set()
    for r in rows:
        if "id" not in r or "verbatim" not in r:
            raise SystemExit("input line without id or verbatim: %r" % (r,))
        if r["id"] in seen:
            raise SystemExit("duplicate id %r" % (r["id"],))
        seen.add(r["id"])
        if not isinstance(r["verbatim"], str):
            raise SystemExit("verbatim must be a string for id %r" % (r["id"],))
        term_list(r.get("terms"))


def done_ids(out_path, retry_errors):
    done = set()
    if not os.path.exists(out_path):
        return done
    for r in read_jsonl(out_path):
        if r.get("error") and retry_errors:
            continue
        done.add(r["id"])
    return done


def run(args, client, prompt):
    rows = read_jsonl(args.inp)
    validate_input(rows)
    if args.resume:
        skip = done_ids(args.out, args.retry_errors)
    else:
        if os.path.exists(args.out):
            raise SystemExit("%s exists; pass --resume to continue it" % args.out)
        skip = set()
    todo = [r for r in rows if r["id"] not in skip]
    sha = prompt_sha(prompt)
    lock = threading.Lock()
    counts = {"ok": 0, "error": 0, "empty_in": 0}
    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as f, \
            ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {pool.submit(rewrite_one, client, prompt, r["verbatim"], r.get("terms")): r for r in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            r = futs[fut]
            try:
                out, reason = fut.result()
            except RuntimeError as e:
                out, reason = None, "endpoint: %s" % e
            line = {"id": r["id"], "rewrite": out, "prompt_sha": sha, "model": client.model}
            if reason:
                line["error"] = reason
                counts["error"] += 1
            else:
                counts["ok"] += 1
                if tn.is_blank(r["verbatim"]):
                    counts["empty_in"] += 1
            with lock:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
                f.flush()
            if n % 200 == 0 or n == len(todo):
                rate = n / max(1e-6, time.time() - t0)
                print("%d/%d done, %d errors, %.2f items/s" % (n, len(todo), counts["error"], rate),
                      file=sys.stderr)
    counts["skipped_resume"] = len(skip)
    print(json.dumps(counts))
    return counts


# --- held-out check --------------------------------------------------------------

def load_heldout(path=HELDOUT_PATH):
    return json.load(open(path, encoding="utf-8"))


def heldout_counts(items, outputs):
    """Counts from eval/strict.check over the held-out items. outputs: {id: text or None}."""
    c = {"items": 0, "no_valid_reply": 0, "strict_pass": 0, "numbers_missing": 0, "terms_wrong": 0,
         "insertions": 0, "language_changed": 0, "clean_changed": 0, "empty_press_failed": 0,
         "fillers_left": 0, "retracted_kept": 0, "longer": 0, "unchanged_needed_rewrite": 0}
    for h in items:
        it = eval_data.Item(h["id"], h["verbatim"], h["terms"], h.get("language"))
        it.clean = bool(h.get("clean"))
        out = outputs.get(h["id"])
        c["items"] += 1
        if out is None:
            c["no_valid_reply"] += 1
        r = strict.check(it, out or "", missing_output=out is None)
        c["strict_pass"] += int(bool(r["strict_pass"]))
        if r["nothing_said"]:
            c["empty_press_failed"] += int(not r["empty_ok"])
            continue
        c["numbers_missing"] += int(not r["numbers_ok"])
        c["terms_wrong"] += int(not r["terms_ok"])
        c["insertions"] += r["insertions_n"]
        c["language_changed"] += int(not r["language_ok"])
        c["clean_changed"] += int(r["passthrough_ok"] is False)
        c["fillers_left"] += int(r["fillers_left"] > 0)
        c["retracted_kept"] += int(bool(r["retracted_kept"]))
        c["longer"] += int(bool(r["longer"]))
        c["unchanged_needed_rewrite"] += int(bool(r["unchanged_needed_rewrite"]))
    return c


def gate_passes(c, need=9):
    """E5 gate: at least `need` strict passes, no translation, no lost number."""
    return c["strict_pass"] >= need and c["language_changed"] == 0 and c["numbers_missing"] == 0


def check_heldout(client, prompt, path=HELDOUT_PATH, replies=None):
    items = load_heldout(path)["items"]
    outputs = {}
    rows = []
    for h in items:
        t0 = time.time()
        out, reason = rewrite_one(client, prompt, h["verbatim"], h["terms"])
        outputs[h["id"]] = out
        it = eval_data.Item(h["id"], h["verbatim"], h["terms"], h.get("language"))
        it.clean = bool(h.get("clean"))
        r = strict.check(it, out or "", missing_output=out is None)
        rows.append({"id": h["id"], "category": h.get("category"), "reply": out, "reason": reason,
                     "approved": h["approved"], "strict_pass": bool(r["strict_pass"]),
                     "seconds": round(time.time() - t0, 2)})
    c = heldout_counts(items, outputs)
    if replies:
        with open(replies, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(c, sort_keys=True))
    return c


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--out")
    ap.add_argument("--check-heldout", action="store_true")
    ap.add_argument("--replies", help="with --check-heldout, write each reply and its result here (JSONL)")
    ap.add_argument("--gate", type=int, help="with --check-heldout, exit 3 unless at least this many pass "
                    "strictly with no translation and no lost number")
    ap.add_argument("--base-url", default=os.environ.get("TEACHER_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("TEACHER_MODEL"))
    ap.add_argument("--api-key", default=os.environ.get("TEACHER_API_KEY"))
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--retry-errors", action="store_true", help="with --resume, redo lines marked error")
    ap.add_argument("--no-think-kwarg", action="store_true",
                    help="do not send chat_template_kwargs.enable_thinking=false")
    ap.add_argument("--prompt", default=PROMPT_PATH)
    a = ap.parse_args(argv)
    if not a.model:
        ap.error("--model (or TEACHER_MODEL) is required")
    if not a.check_heldout and not (a.inp and a.out):
        ap.error("--in and --out are required unless --check-heldout")
    return a


def main(argv=None):
    a = parse_args(argv)
    prompt = load_prompt(a.prompt)
    client = Client(a.base_url, a.model, a.api_key, a.max_tokens, a.timeout,
                    no_think_kwarg=not a.no_think_kwarg)
    if a.check_heldout:
        c = check_heldout(client, prompt, replies=a.replies)
        if a.gate is not None:
            ok = gate_passes(c, a.gate)
            print("gate %s: %d of %d strict, %d translated, %d lost a number"
                  % ("PASS" if ok else "FAIL", c["strict_pass"], c["items"], c["language_changed"],
                     c["numbers_missing"]))
            if not ok:
                sys.exit(3)
    else:
        run(a, client, prompt)


if __name__ == "__main__":
    main()
