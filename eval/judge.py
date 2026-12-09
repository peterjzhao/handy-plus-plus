"""The judge: rubric writing (once per dictation, saved) and rubric answering
(per system output, several votes, majority).

Method after AgenticASR (arXiv 2607.28175): about 7 atomic yes/no questions
per dictation, every question judged more than once, majority vote. Here
every question is phrased so that "yes" means the output is right.

Backends: an OpenAI-compatible chat endpoint, a file exchange
(requests.jsonl out, responses.jsonl in), or any callable (tests).
All replies are cached by request key, so a rerun with the same inputs asks
nothing new and scores the same.
"""

import concurrent.futures
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request

import textnorm as tn
from data import read_jsonl, write_jsonl

RUBRIC_PROMPT_VERSION = "rubric-v1"
ANSWER_PROMPT_VERSION = "answer-v1"

CATEGORIES = ("content", "added", "filler", "correction", "tighten", "voice", "language",
              "question", "literal", "unchanged")
# A "no" on these is a dropped or invented fact.
FACT_CATEGORIES = ("content", "added")

RULES = """1. Say what he meant in the fewest words that keep every fact. Drop fillers, false starts, repetition, and hedges that carry no information ("I believe", "or something", "kind of").
2. Apply spoken corrections and keep only the final version.
3. Keep every name, number, identifier, file name, command and technical term, spelled as on screen when it is on screen. Code and commands he dictates stay literal.
4. Never drop a request, a question, a condition or a reason. Never add a fact, a greeting or politeness he did not say.
5. A question stays a question and an instruction stays an instruction, in his order.
6. Keep his voice: first person, plain and direct, contractions allowed, no formal register.
7. Keep uncertainty when it is the point of the sentence ("I'm not sure this works"); turn a vague quantity into "about N".
8. Numbers as digits. Plain sentences, no lists or headings.
9. Mandarin stays Mandarin and mixed stays mixed. Never translate.
10. No speech gives no text."""

# Approved pairs (docs/handy-plus/rewrite-samples.md), chosen to cover the rules.
EXAMPLES = [
    ("I set up the collab CLI earlier, which means you can like run the eval on an L4 I think, for, you know, maybe 2 hours or so. That should be plenty for this right.",
     "I set up the Colab CLI, so you can run the eval on an L4 for about 2 hours. That should be plenty for this, right?"),
    ("um so can you go into the, uh, the settings page and like add a toggle for, for the context thing, the screen context, and make it default to on, actually no make it default to off",
     "Add a toggle for screen context to the settings page, off by default."),
    ("hey Jev, um, are you free to look at my PR sometime today, it's the one for the, the whisper gate, no rush though",
     "Hey Jev, can you look at my whisper gate PR sometime today? No rush."),
    ("let's do Thursday at three, actually Friday works better for me, Friday at three thirty",
     "Let's do Friday at 3:30."),
    ("I'm not sure if this is right but I think the VAD is dropping the first word, like, every time I start with a quiet word",
     "I'm not sure this is right, but I think the VAD drops the first word whenever I start with a quiet word."),
    ("the commit message should be, quote, fix colon handle empty recordings, end quote",
     "The commit message should be \"fix: handle empty recordings\"."),
    ("Ship the smaller model first and measure it.",
     "Ship the smaller model first and measure it."),
    ("明天的会改到下午三点，不对，改到四点", "明天的会改到下午四点。"),
    ("so the thing is, 我妈妈 is visiting next week, so I, like, won't be around on Wednesday",
     "我妈妈 is visiting next week, so I won't be around on Wednesday."),
]


def _examples_text():
    return "\n\n".join("Said: %s\nRight output: %s" % (a, b) for a, b in EXAMPLES)


RUBRIC_SYSTEM = """You write grading rubrics for a dictation app. A user dictates; the app must paste a tightened restatement of what he meant, not a transcript. You see what he said, word for word, and the words that were on his screen. You do not see any output. Write the yes/no questions a grader will ask about an output.

The rewrite rules the output must follow:
%s

Approved examples of what he said and the right output:

%s

Write about 7 atomic questions (between 4 and 10). Each question checks one thing, can be answered from the output alone plus what he said, and is phrased so that YES means the output is right. Use these categories:
- content: one question per fact that must survive, after spoken corrections are applied: each name, number, time, identifier, request, question, condition and reason. Quote the key word or number. For a corrected item, ask for the final version only ("Does the output say Friday at 3:30, with no mention of Thursday?").
- added: exactly one question: "Does the output avoid adding any fact, name, number, greeting, politeness or request that he did not say?"
- filler: are fillers, false starts and repetitions gone (name the ones in this dictation)?
- correction: only when he corrected himself: is only the final version kept?
- tighten: is it said in noticeably fewer words with hedges that carry no information gone, while uncertainty that is the point is kept?
- voice: first person, plain and direct, no formal register, no list or heading?
- language: exactly one question: is it in the same language mix as what he said, with nothing translated?
- question: when he asked something: is each question still a question, and each instruction still an instruction, in his order?
- literal: when he dictated a command, code, file name or quote: is it written literally and exactly (give the exact expected form)?
- unchanged: only when what he said is already clean and needs no edit: is the output the same words as what he said, ignoring case and punctuation?

Decide first whether what he said is already clean (no filler, no false start, no correction, nothing to tighten). If it is, ask the unchanged question and do not ask filler, tighten or correction questions.

Reply with JSON only, no prose, in this shape:
{"already_clean": false, "questions": [{"id": "q1", "category": "content", "text": "..."}]}""" % (RULES, _examples_text())

RUBRIC_USER = """What he said (word for word):
<<<
%s
>>>

Words on his screen (spelling to use when he said them; a word he did not say must not appear):
%s

Write the rubric."""

ANSWER_SYSTEM = """You grade one output of a dictation app against a fixed list of yes/no questions. The app must paste a tightened restatement of what the user meant, following these rules:
%s

Approved examples of what he said and the right output:

%s

Grade strictly:
- Answer each question from the output and what he said only. YES means the output clearly meets it. If you are unsure, answer NO.
- A fact counts as kept only if the output states it with the same meaning: same number, same name spelled the same, same request, same condition. A changed number, a name spelled differently or a softened request is NO.
- Spoken corrections apply: the version he took back must not be in the output.
- Paraphrase is fine when the meaning is the same.

Reply with JSON only, no prose, in this shape:
{"answers": {"q1": {"answer": "yes", "why": "at most 12 words"}, "q2": {"answer": "no", "why": "..."}}}""" % (RULES, _examples_text())

ANSWER_USER = """What he said (word for word):
<<<
%s
>>>

Words on his screen: %s

The output to grade:
<<<
%s
>>>

Questions:
%s

Answer every question."""


def _terms_text(terms):
    return ", ".join(terms) if terms else "(none)"


def rubric_messages(item):
    return [
        {"role": "system", "content": RUBRIC_SYSTEM},
        {"role": "user", "content": RUBRIC_USER % (item.said.strip(), _terms_text(item.terms))},
    ]


def answer_messages(item, rubric, output):
    qs = "\n".join("%s. %s" % (q["id"], q["text"]) for q in rubric["questions"])
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": ANSWER_USER % (item.said.strip(), _terms_text(item.terms),
                                                   (output or "").strip() or "(empty)", qs)},
    ]


# ---------------------------------------------------------------------------
# Requests, cache and backends
# ---------------------------------------------------------------------------

def request(rid, messages, model, temperature, seed, max_tokens=1200):
    body = {"model": model, "messages": messages, "temperature": temperature, "seed": seed,
            "max_tokens": max_tokens}
    key = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:32]
    return {"key": key, "id": rid, "body": body}


class JudgePending(Exception):
    """The file exchange wrote requests that have no responses yet."""

    def __init__(self, n, path, done=()):
        Exception.__init__(self, "%d judge requests waiting in %s" % (n, path))
        self.n, self.path, self.done = n, path, list(done)


class Cache(object):
    def __init__(self, path):
        self.path = path
        self.data = {}
        if path and os.path.exists(path):
            for r in read_jsonl(path):
                self.data[r["key"]] = r["content"]

    def get(self, key):
        return self.data.get(key)

    def put_many(self, rows):
        if not rows:
            return
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                for key, content in rows:
                    f.write(json.dumps({"key": key, "content": content}, ensure_ascii=False) + "\n")
        for key, content in rows:
            self.data[key] = content


class CallableBackend(object):
    """fn(request) -> reply text. For tests and for wrapping anything else."""

    name = "callable"

    def __init__(self, fn):
        self.fn = fn

    def complete(self, requests):
        return [(r["key"], self.fn(r)) for r in requests]


class OpenAIBackend(object):
    """Any OpenAI-compatible /chat/completions endpoint.

    HANDY_JUDGE_BASE_URL (e.g. http://host:8000/v1), HANDY_JUDGE_MODEL,
    HANDY_JUDGE_API_KEY (optional), HANDY_JUDGE_CONCURRENCY (default 8).
    """

    name = "openai"

    def __init__(self, base_url=None, model=None, api_key=None, concurrency=None, timeout=180):
        self.base_url = (base_url or os.environ.get("HANDY_JUDGE_BASE_URL") or "").rstrip("/")
        self.model = model or os.environ.get("HANDY_JUDGE_MODEL")
        self.api_key = api_key if api_key is not None else os.environ.get("HANDY_JUDGE_API_KEY", "")
        self.concurrency = int(concurrency or os.environ.get("HANDY_JUDGE_CONCURRENCY", "8"))
        self.timeout = timeout
        if not self.base_url or not self.model:
            raise ValueError("set HANDY_JUDGE_BASE_URL and HANDY_JUDGE_MODEL")

    def _one(self, req):
        body = dict(req["body"])
        body["model"] = self.model
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        last = None
        for attempt in range(5):
            try:
                r = urllib.request.Request(self.base_url + "/chat/completions", data=data, headers=headers)
                with urllib.request.urlopen(r, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return req["key"], payload["choices"][0]["message"]["content"] or ""
            except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
                last = e
                time.sleep(min(30, 2 ** attempt))
        raise RuntimeError("judge endpoint failed after 5 tries: %s" % type(last).__name__)

    def complete(self, requests):
        with concurrent.futures.ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(self._one, requests))


class FileExchangeBackend(object):
    """Writes requests.jsonl and stops; reads responses.jsonl on the next run.

    requests.jsonl: {"key", "id", "body": {"model", "messages", "temperature",
    "seed", "max_tokens"}} per line. responses.jsonl: {"key", "content"} per
    line, content being the model's reply text.
    """

    name = "file"

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def complete(self, requests):
        resp_path = os.path.join(self.folder, "responses.jsonl")
        got = {}
        if os.path.exists(resp_path):
            for r in read_jsonl(resp_path):
                if "key" in r and isinstance(r.get("content"), str):
                    got[r["key"]] = r["content"]
        done = [(r["key"], got[r["key"]]) for r in requests if r["key"] in got]
        waiting = [r for r in requests if r["key"] not in got]
        if waiting:
            req_path = os.path.join(self.folder, "requests.jsonl")
            write_jsonl(req_path, waiting)
            raise JudgePending(len(waiting), req_path, done)
        return done


def run_requests(backend, cache, requests):
    """Fills the cache for all requests; returns {key: reply}."""
    todo, seen = [], set()
    for r in requests:
        if cache.get(r["key"]) is None and r["key"] not in seen:
            todo.append(r)
            seen.add(r["key"])
    if todo:
        try:
            cache.put_many(backend.complete(todo))
        except JudgePending as e:
            cache.put_many(e.done)
            raise
    return {r["key"]: cache.get(r["key"]) for r in requests}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_json(text):
    """The first JSON object in a reply (tolerates code fences and prose)."""
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    return None


STANDARD = {
    "added": "Does the output avoid adding any fact, name, number, greeting, politeness or request that he did not say?",
    "language": "Is the output in the same language mix as what he said, with nothing translated?",
    "unchanged": "Is the output the same words as what he said, ignoring case and punctuation?",
}


def normalise_rubric(parsed):
    """A valid rubric from a parsed reply, or None. Adds the standard
    'added' and 'language' questions when missing, and 'unchanged' when the
    rubric says the dictation is already clean."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get("questions"), list):
        return None
    qs = []
    for q in parsed["questions"]:
        if not isinstance(q, dict):
            continue
        text = str(q.get("text") or "").strip()
        cat = str(q.get("category") or "").strip().lower()
        if not text or cat not in CATEGORIES:
            continue
        qs.append({"category": cat, "text": text})
    if not any(q["category"] == "content" for q in qs):
        return None
    clean = bool(parsed.get("already_clean"))
    for cat in ("added", "language") + (("unchanged",) if clean else ()):
        if not any(q["category"] == cat for q in qs):
            qs.append({"category": cat, "text": STANDARD[cat]})
    qs = qs[:12]
    for i, q in enumerate(qs, 1):
        q["id"] = "q%d" % i
    return {"already_clean": clean, "questions": qs}


def parse_answers(text, rubric):
    """{qid: True/False} for one vote; a question with no clear answer is
    False (stricter reading). Returns (answers, why, valid)."""
    parsed = parse_json(text)
    answers, why, valid = {}, {}, isinstance(parsed, dict) and isinstance(parsed.get("answers"), dict)
    got = parsed.get("answers") if valid else {}
    for q in rubric["questions"]:
        a = got.get(q["id"])
        if isinstance(a, dict):
            w = a.get("why")
            a = a.get("answer")
            if w:
                why[q["id"]] = str(w)[:200]
        a = str(a).strip().lower() if a is not None else ""
        if a not in ("yes", "no"):
            valid = False
        answers[q["id"]] = a == "yes"
    return answers, why, valid


# ---------------------------------------------------------------------------
# Rubrics (step one) and answers (step two)
# ---------------------------------------------------------------------------

def _seed(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def load_rubrics(path):
    if not os.path.exists(path):
        return {}
    return {r["id"]: r for r in read_jsonl(path)}


def ensure_rubrics(items, backend, cache, path, model_label, max_tries=3):
    """Writes a rubric for every item that has none; returns {id: rubric}.

    Rubrics are written once at temperature 0 and saved; every system is
    then graded on the same questions. An item whose replies stay invalid
    after max_tries gets no rubric and is reported."""
    rubrics = load_rubrics(path)
    changed = False
    failed = []
    for it in items:
        rub = rubrics.get(it.id)
        if rub and rub.get("said_sha") != hashlib.sha256(it.said.encode("utf-8")).hexdigest()[:16]:
            del rubrics[it.id]  # the said text changed since: write a new rubric
    pending = [it for it in items if not it.nothing_said and it.id not in rubrics]
    for attempt in range(max_tries):
        if not pending:
            break
        reqs = [request("rubric:%s:%d" % (it.id, attempt), rubric_messages(it), model_label, 0.0 if attempt == 0 else 0.3,
                        _seed("rubric", it.id, attempt)) for it in pending]
        replies = run_requests(backend, cache, reqs)
        still = []
        for it, rq in zip(pending, reqs):
            rub = normalise_rubric(parse_json(replies.get(rq["key"])))
            if rub is None:
                still.append(it)
                continue
            rub.update({"id": it.id, "prompt_version": RUBRIC_PROMPT_VERSION, "model": model_label,
                        "said_sha": hashlib.sha256(it.said.encode("utf-8")).hexdigest()[:16]})
            rubrics[it.id] = rub
            changed = True
        pending = still
    failed = [it.id for it in pending]
    if changed:
        write_jsonl(path, [rubrics[k] for k in sorted(rubrics, key=str)])
    return rubrics, failed


def answer_requests(system, item, rubric, output, runs, votes, model_label, temperature):
    reqs = []
    for run in range(runs):
        for vote in range(votes):
            reqs.append((run, vote, request(
                "answer:%s:%s:r%d:v%d" % (system, item.id, run, vote),
                answer_messages(item, rubric, output), model_label, temperature,
                _seed("answer", item.id, run, vote))))
    return reqs


def majority(bools):
    """True only on a strict majority; a tie is False (stricter reading)."""
    yes = sum(1 for b in bools if b)
    return yes * 2 > len(bools)


def judge_item(item, rubric, output, replies_by_rv, runs, votes):
    """Aggregates the votes for one (system, item). replies_by_rv maps
    (run, vote) to reply text. Returns a dict for the per-item file."""
    if item.nothing_said:
        ok = tn.is_blank(output)
        return {"pass": ok, "fact_error": False, "run_pass": [ok] * runs, "questions": [],
                "invalid_votes": 0, "note": "nothing said"}
    if tn.is_blank(output):
        return {"pass": False, "fact_error": True, "run_pass": [False] * runs,
                "questions": [{"id": q["id"], "category": q["category"], "text": q["text"],
                               "pass": False, "votes": [], "run_pass": [False] * runs}
                              for q in rubric["questions"]],
                "invalid_votes": 0, "note": "empty output"}
    per_q = {q["id"]: {"votes": [[] for _ in range(runs)], "why": []} for q in rubric["questions"]}
    invalid = 0
    for (run, vote), text in sorted(replies_by_rv.items()):
        answers, why, valid = parse_answers(text, rubric)
        if not valid:
            invalid += 1
        for qid, a in answers.items():
            per_q[qid]["votes"][run].append(a)
            if qid in why and not a:
                per_q[qid]["why"].append(why[qid])
    questions = []
    for q in rubric["questions"]:
        v = per_q[q["id"]]["votes"]
        flat = [b for run_votes in v for b in run_votes]
        questions.append({
            "id": q["id"], "category": q["category"], "text": q["text"],
            "pass": majority(flat),
            "run_pass": [majority(rv) for rv in v],
            "votes": ["".join("y" if b else "n" for b in rv) for rv in v],
            "why_no": per_q[q["id"]]["why"][:3],
        })
    passed = all(q["pass"] for q in questions)
    fact_error = any(not q["pass"] for q in questions if q["category"] in FACT_CATEGORIES)
    run_pass = [all(q["run_pass"][r] for q in questions) for r in range(runs)]
    run_fact = [any(not q["run_pass"][r] for q in questions if q["category"] in FACT_CATEGORIES)
                for r in range(runs)]
    return {"pass": passed, "fact_error": fact_error, "run_pass": run_pass, "run_fact_error": run_fact,
            "questions": questions, "invalid_votes": invalid}


def judge_systems(items, outputs_by_system, rubrics, backend, cache, runs, votes, model_label,
                  temperature):
    """{system: {id: judged dict}}. Raises JudgePending for the file exchange."""
    all_reqs, index = [], []
    for system, outputs in outputs_by_system.items():
        for it in items:
            out = outputs.get(it.id, "")
            if it.nothing_said or tn.is_blank(out) or it.id not in rubrics:
                continue
            for run, vote, rq in answer_requests(system, it, rubrics[it.id], out, runs, votes, model_label,
                                                 temperature):
                all_reqs.append(rq)
                index.append((system, it.id, run, vote, rq["key"]))
    replies = run_requests(backend, cache, all_reqs)
    by = {}
    for system, iid, run, vote, key in index:
        by.setdefault((system, iid), {})[(run, vote)] = replies[key]
    result = {}
    for system, outputs in outputs_by_system.items():
        result[system] = {}
        for it in items:
            if not it.nothing_said and it.id not in rubrics:
                result[system][it.id] = None  # no rubric: reported as unjudged
                continue
            result[system][it.id] = judge_item(it, rubrics.get(it.id), outputs.get(it.id, ""),
                                               by.get((system, it.id), {}), runs, votes)
    return result
