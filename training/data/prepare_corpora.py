"""Build the ~50 hour proof mix on the Colab VM: 16 kHz mono clips of 3 to 28 s with word-for-word
transcripts that keep fillers and false starts. Runs on the VM only (it downloads tens of GB).

Proposed mix (worker Data, 2026-12-08; access and licences checked on the web that day)

| Part | Hours | Kind | Source (access) | Licence |
| --- | --- | --- | --- | --- |
| AMI meetings, headset mics | 25.5 | rewrite | HF `edinburghcstr/ami` config `ihm`, split `train`, not gated | CC BY 4.0 |
| Earnings-22 calls | 11.5 | rewrite | HF `distil-whisper/earnings22` config `chunked`, split `test`, not gated | CC BY-SA 4.0 (base corpus; the HF card states none) |
| Earnings-22, clean sentences | 2.5 | clean | same rows, those that pass the clean test below | CC BY-SA 4.0 |
| LibriTTS-R read sentences | 3.0 | clean | HF `mythicinfinity/libritts_r` config `clean`, split `train.clean.100`, not gated | CC BY 4.0 |
| EARS whispered read passages | about 1.5 (all that is 3 to 28 s) | clean | GitHub release zips `facebookresearch/ears_dataset` p001..p107, read by HTTP range (no 69 GB download) | CC BY-NC 4.0: non-commercial |
| ASCEND English-Mandarin | 5.0 | rewrite | HF `CAiRE/ASCEND` config `main`, splits `train` and `validation`, not gated | CC BY-SA 4.0 |
| No speech: noise, room tone, silence | 1.0 | nospeech (empty target) | MUSAN `noise/` from openslr.org/17 (11 GB tarball), plus generated room tone | CC BY 4.0 and public domain per file |
| Total | 50 | | | |

Why this mix:
- English first (about 89%): the owner dictates little Chinese. Mandarin and mixed is 5 h (10%),
  enough for rule 9 (never translate) to be seen thousands of times; ASCEND is the only ungated,
  commercially usable code-switching set. CS-Dialogue (104 h) is CC BY-NC-SA: left out, available
  with --cs-dialogue-hours if the owner accepts non-commercial terms for a personal model.
- AMI is the largest free conversational English set whose text keeps UM/UH and false starts
  (uppercase, no punctuation; the teacher writes case and punctuation). Meetings about designing a
  remote control: plenty of instructions, questions and corrections, the shapes the owner dictates.
- Earnings-22 adds cased, punctuated verbatim speech with numbers, names and accents (fillers,
  repetitions and partial words kept). It is a common ASR test set: nothing trained here may be
  scored on Earnings-22 later.
- Already clean, unchanged: 7 h of 50 (14% of hours) from Earnings-22 sentences with no filler,
  correction, repeat, hedge or spelled-out number, LibriTTS-R and EARS. Their target is the
  transcript itself, written by no model. The share of items is reported in data_stats.json (read
  clips are shorter, so the item share is higher).
- Whispered and quiet speech: EARS whispered passages (the only free whispered set with
  transcripts; its freeform speech has none). Non-commercial licence: fine for the owner's personal
  model, flagged for anything else; --ears-hours 0 drops it. Each of its 12 passages is read by
  every speaker, so the texts repeat. Very quiet speech is also covered by augment.py level changes.
- No speech: about 1 h (about 2 to 3% of clips) whose target is empty, for rule 10. MUSAN noise can
  hold faint voices; such a clip teaches emptiness for background speech, which is what we want.
- Left out: ICSI meetings (CC BY 4.0, verbatim, but audio comes through a web chooser and NXT
  files need a parser; the best next source past 50 h), People's Speech and VoxPopuli (not
  verbatim), TED-LIUM (non-commercial, fillers replaced), SPGISpeech and GigaSpeech (gated), Santa
  Barbara corpus (no derivatives), Buckeye (sign-up), Switchboard and Fisher (paid).

Cutting: utterances as the corpus segments them (AMI's Kaldi segmentation, Earnings-22 chunks,
ASCEND clips, LibriTTS-R sentences, EARS passages). An utterance under 3 s is joined to the next
one of the same speaker in the same session while the gap is at most 0.5 s and the clip stays
under 28 s (the gap is filled with silence of its own length); a clip is closed as soon as it
reaches 3 s, so clips stay as short as the corpus makes them. Earnings-22 has no speaker field and
is never joined. Anything outside 3 to 28 s is dropped (28 s cap: batch 4 on the L4 ran out of
memory on 32 s clips in E2b). Rows with <inaudible>, <crosstalk> or other tags are dropped.

Dev slice: whole sessions (AMI meeting, Earnings-22 call, ASCEND session, LibriTTS-R and EARS
speaker, MUSAN file) go to dev when an MD5 of corpus and session falls under --dev-share (5%),
never single segments.

Outputs in --root (default /content/data/mix):
  wav/<id>.wav            16 kHz mono PCM16
  manifest.jsonl          id, corpus, licence, split, session, speaker, audio, duration,
                          verbatim, kind (rewrite, clean, nospeech), target (clean and nospeech
                          only), language (en, zh, mixed), parts (source utterance ids)
  teacher_in.jsonl        {id, verbatim, terms: []} for the rewrite items, for teacher.py
  data_stats.json         hours and items per corpus, kind, split and language; clip length
                          distribution (mean, median, p90, p99, max, histogram)

Needs on the VM: numpy, scipy (resampling), soundfile, datasets (any version that can stream
parquet), huggingface_hub, curl. eval/ must sit beside training/ (for eval/textnorm.py).

    python3 training/data/prepare_corpora.py --root /content/data/mix          # everything
    python3 training/data/prepare_corpora.py --root ... --only ami --ami-hours 2  # one part
"""

import argparse
import hashlib
import io
import json
import os
import random
import re
import statistics
import sys
import tarfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
EVAL = os.path.join(REPO, "eval")
if EVAL not in sys.path:
    sys.path.insert(0, EVAL)
import textnorm as tn  # noqa: E402

SR = 16000
MIN_S = 3.0
MAX_S = 28.0
MAX_GAP_S = 0.5

LICENCES = {
    "ami": "CC BY 4.0",
    "earnings22": "CC BY-SA 4.0",
    "libritts_r": "CC BY 4.0",
    "ears": "CC BY-NC 4.0",
    "ascend": "CC BY-SA 4.0",
    "cs_dialogue": "CC BY-NC-SA 4.0",
    "nospeech": "CC BY 4.0 / public domain (MUSAN); generated",
}

DEFAULT_HOURS = {"ami": 25.5, "earnings22": 11.5, "earnings22_clean": 2.5, "libritts_r": 3.0,
                 "ears": 1.5, "ascend": 5.0, "nospeech": 1.0}

MUSAN_URLS = ["https://openslr.elda.org/resources/17/musan.tar.gz",   # 8 MB/s from Colab, 2026-12-08
              "https://www.openslr.org/resources/17/musan.tar.gz",    # about 2 MB/s
              "https://us.openslr.org/resources/17/musan.tar.gz"]     # certificate did not match
EARS_ZIP = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset/p%03d.zip"
EARS_TRANSCRIPTS = "https://raw.githubusercontent.com/facebookresearch/ears_dataset/main/transcripts.json"


# --- pure rules (tested on the Mac) ---------------------------------------------------

def is_dev(corpus, session, dev_share=0.05):
    h = hashlib.md5(("%s|%s" % (corpus, session)).encode("utf-8")).hexdigest()
    return int(h[:8], 16) / float(0xFFFFFFFF) < dev_share


_TAG_RE = re.compile(r"<[^>]*>|\[[^\]]*\]")
_NUMBER_WORD_RE = re.compile(
    r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|"
    r"ninety|hundred|thousand|million|billion|percent|dozen|half|quarter)\b", re.I)
_HEDGE_RE = re.compile(r"\b(i think|i guess|i believe|kind of|sort of|or something|basically|"
                       r"actually|you know|i mean)\b", re.I)


def has_tags(text):
    return bool(_TAG_RE.search(text or ""))


def has_number_words(text):
    return bool(_NUMBER_WORD_RE.search(text or "")) or bool(re.search(r"[零〇一二两三四五六七八九十百千万亿]", text or ""))


def is_clean_sentence(text, min_words=5):
    """Already clean, so the target is the transcript itself: no filler, no spoken correction, no
    repeated word, no hedge, no spelled-out number (rule 8 would turn it into digits), no partial
    word, cased with closing punctuation."""
    t = (text or "").strip()
    if not t or has_tags(t) or len(tn.latin_words(t)) < min_words:
        return False
    if not tn.looks_clean(t) or _HEDGE_RE.search(t) or has_number_words(t):
        return False
    if re.search(r"\b\w+-(\s|$)", t):  # partial word such as "w- what"
        return False
    if not t[0].isupper() or t[-1] not in ".?!":
        return False
    return True


def language_of(text):
    cjk = tn.cjk_count(text)
    lat = len(tn.latin_words(text))
    if cjk == 0:
        return "en"
    if lat == 0:
        return "zh"
    return "mixed"


class GroupBuilder(object):
    """Turns a stream of utterances into clips.

    An utterance is a dict with session, speaker, start, end (seconds), text, id. An open clip is
    kept per (session, speaker); a clip under MIN_S takes the next utterance of the same speaker
    when the gap is at most max_gap and the clip stays within MAX_S. Clips are returned as lists
    of utterances once closed; only clips of MIN_S to MAX_S are returned. max_gap < 0 never joins.
    """

    def __init__(self, min_s=MIN_S, max_s=MAX_S, max_gap=MAX_GAP_S):
        self.min_s, self.max_s, self.max_gap = min_s, max_s, max_gap
        self.open = {}
        self.dropped = {"too_short": 0, "too_long": 0}

    def _span(self, group):
        return group[-1]["end"] - group[0]["start"]

    def _close(self, group):
        d = self._span(group)
        if d < self.min_s:
            self.dropped["too_short"] += 1
            return []
        if d > self.max_s:
            self.dropped["too_long"] += 1
            return []
        return [group]

    def add(self, utt):
        key = (utt["session"], utt.get("speaker"))
        out = []
        g = self.open.get(key)
        if g is not None:
            gap = utt["start"] - g[-1]["end"]
            fits = (self._span(g) < self.min_s and self.max_gap >= 0 and -0.05 <= gap <= self.max_gap
                    and utt["end"] - g[0]["start"] <= self.max_s)
            if fits:
                g.append(utt)
                if self._span(g) >= self.min_s:
                    out += self._close(self.open.pop(key))
                return out
            out += self._close(self.open.pop(key))
        if utt["end"] - utt["start"] >= self.min_s or self.max_gap < 0:
            out += self._close([utt])
        else:
            self.open[key] = [utt]
        return out

    def flush(self):
        out = []
        for key in list(self.open):
            out += self._close(self.open.pop(key))
        return out


def clip_text(group):
    return " ".join(" ".join(u["text"].split()) for u in group)


def gaps(group, max_gap=MAX_GAP_S):
    """Silence to put before each utterance after the first, in seconds."""
    return [min(max(0.0, b["start"] - a["end"]), max(0.0, max_gap)) for a, b in zip(group, group[1:])]


class Budget(object):
    """Stops a corpus at its hours, with at most cap_s seconds per session and per speaker."""

    def __init__(self, hours, session_cap_s=None, speaker_cap_s=None):
        self.left = hours * 3600.0
        # A dry run at minutes of audio would get per-session and per-speaker caps of a few
        # seconds, shorter than one clip, and read the whole corpus. PREP_CAP_FLOOR_S raises them.
        floor = float(os.environ.get("PREP_CAP_FLOOR_S", "0"))
        session_cap_s = session_cap_s and max(session_cap_s, floor)
        speaker_cap_s = speaker_cap_s and max(speaker_cap_s, floor)
        self.session_cap_s, self.speaker_cap_s = session_cap_s, speaker_cap_s
        self.by_session, self.by_speaker = {}, {}

    def full(self):
        return self.left <= 0

    def take(self, session, speaker, seconds):
        if self.left <= 0:
            return False
        s = self.by_session.get(session, 0.0)
        if self.session_cap_s and s + seconds > self.session_cap_s:
            return False
        k = (session, speaker)
        p = self.by_speaker.get(k, 0.0)
        if self.speaker_cap_s and p + seconds > self.speaker_cap_s:
            return False
        self.by_session[session] = s + seconds
        self.by_speaker[k] = p + seconds
        self.left -= seconds
        return True


def length_stats(durations):
    d = sorted(durations)
    if not d:
        return {"clips": 0}

    def pct(p):
        return round(d[min(len(d) - 1, int(p * len(d)))], 2)

    bins = [(3, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 28.0001)]
    return {
        "clips": len(d), "hours": round(sum(d) / 3600.0, 3), "mean_s": round(statistics.mean(d), 2),
        "median_s": round(statistics.median(d), 2), "p90_s": pct(0.9), "p99_s": pct(0.99),
        "min_s": round(d[0], 2), "max_s": round(d[-1], 2),
        "histogram": {"%g-%g" % (a, min(b, 28)): sum(1 for x in d if a <= x < b) for a, b in bins},
    }


def summarise(rows):
    out = {"total": length_stats([r["duration"] for r in rows])}
    for field in ("corpus", "kind", "split", "language"):
        groups = {}
        for r in rows:
            groups.setdefault(r[field], []).append(r["duration"])
        out["by_" + field] = {k: {"clips": len(v), "hours": round(sum(v) / 3600.0, 3),
                                  "clip_share": round(len(v) / float(len(rows)), 4),
                                  "hour_share": round(sum(v) / max(1e-9, sum(r["duration"] for r in rows)), 4)}
                              for k, v in sorted(groups.items())}
    return out


def validate_row(r):
    """Raises ValueError when a manifest row breaks the rules."""
    need = ("id", "corpus", "split", "session", "audio", "duration", "verbatim", "kind", "language")
    for k in need:
        if k not in r:
            raise ValueError("%s: missing %s" % (r.get("id"), k))
    if r["kind"] not in ("rewrite", "clean", "nospeech"):
        raise ValueError("%s: bad kind" % r["id"])
    if not (MIN_S - 1e-3 <= r["duration"] <= MAX_S + 1e-3):
        raise ValueError("%s: duration %.2f outside %g to %g s" % (r["id"], r["duration"], MIN_S, MAX_S))
    if r["split"] not in ("train", "dev"):
        raise ValueError("%s: bad split" % r["id"])
    if r["kind"] == "nospeech":
        if r["verbatim"] != "" or r.get("target") != "":
            raise ValueError("%s: no-speech item with text" % r["id"])
    elif not r["verbatim"].strip():
        raise ValueError("%s: speech item without text" % r["id"])
    if r["kind"] == "clean" and r.get("target") != r["verbatim"]:
        raise ValueError("%s: clean item whose target is not its transcript" % r["id"])
    if has_tags(r["verbatim"]):
        raise ValueError("%s: tag left in transcript" % r["id"])


def check_sessions_disjoint(rows):
    split_of = {}
    for r in rows:
        k = (r["corpus"], r["session"])
        if split_of.setdefault(k, r["split"]) != r["split"]:
            raise ValueError("session %s/%s is in both train and dev" % k)


# --- audio (VM) --------------------------------------------------------------------------

def _np():
    import numpy as np
    return np


def decode(audio_field):
    """float32 mono 16 kHz from a datasets Audio(decode=False) value or a path."""
    np = _np()
    import soundfile as sf
    if isinstance(audio_field, dict):
        if audio_field.get("bytes"):
            src = io.BytesIO(audio_field["bytes"])
        else:
            src = audio_field["path"]
    else:
        src = audio_field
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    return to_16k(x.mean(axis=1), sr)


def to_16k(x, sr):
    np = _np()
    if sr == SR:
        return x.astype(np.float32)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(SR, sr)
    return resample_poly(x, SR // g, sr // g).astype(np.float32)


def join_audio(arrays, gap_s):
    np = _np()
    parts = [arrays[0]]
    for a, g in zip(arrays[1:], gap_s):
        parts.append(np.zeros(int(round(g * SR)), dtype=np.float32))
        parts.append(a)
    return np.concatenate(parts)


def write_wav(path, x):
    import soundfile as sf
    np = _np()
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.999:
        x = x * (0.999 / peak)
    sf.write(path, x, SR, subtype="PCM_16")


# --- writer ---------------------------------------------------------------------------------

class Writer(object):
    """Collects manifest rows. With rebuild=set of corpora, rows of other corpora already in
    root/manifest.jsonl are kept, so parts can be built in separate runs (--only)."""

    def __init__(self, root, dev_share, rebuild=None):
        self.root = root
        self.wav_dir = os.path.join(root, "wav")
        os.makedirs(self.wav_dir, exist_ok=True)
        self.dev_share = dev_share
        self.rows = []
        old = os.path.join(root, "manifest.jsonl")
        if rebuild is not None and os.path.exists(old):
            with open(old, encoding="utf-8") as f:
                self.rows = [r for r in (json.loads(x) for x in f if x.strip())
                             if r["corpus"] not in rebuild]
        self.ids = {r["id"] for r in self.rows}

    def add(self, corpus, session, speaker, group, audio, kind, verbatim=None, language=None):
        verbatim = clip_text(group) if verbatim is None else verbatim
        base = "%s_%s" % (corpus, hashlib.md5(("|".join(str(u["id"]) for u in group)).encode()).hexdigest()[:12])
        rid = base
        n = 1
        while rid in self.ids:
            n += 1
            rid = "%s_%d" % (base, n)
        path = os.path.join(self.wav_dir, rid + ".wav")
        write_wav(path, audio)
        row = {
            "id": rid, "corpus": corpus.split("_clean")[0], "licence": LICENCES[corpus.split("_clean")[0]],
            "split": "dev" if is_dev(corpus.split("_clean")[0], session, self.dev_share) else "train",
            "session": str(session), "speaker": None if speaker is None else str(speaker), "audio": path,
            "duration": round(len(audio) / float(SR), 3), "verbatim": verbatim, "kind": kind,
            "start": round(float(group[0]["start"]), 3), "end": round(float(group[-1]["end"]), 3),
            "language": language or language_of(verbatim), "parts": [str(u["id"]) for u in group],
        }
        if kind in ("clean", "nospeech"):
            row["target"] = verbatim
        validate_row(row)
        self.ids.add(rid)
        self.rows.append(row)
        return row

    def save(self):
        check_sessions_disjoint(self.rows)
        with open(os.path.join(self.root, "manifest.jsonl"), "w", encoding="utf-8") as f:
            for r in self.rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(self.root, "teacher_in.jsonl"), "w", encoding="utf-8") as f:
            for r in self.rows:
                if r["kind"] == "rewrite":
                    f.write(json.dumps({"id": r["id"], "verbatim": r["verbatim"], "terms": []},
                                       ensure_ascii=False) + "\n")
        stats = summarise(self.rows)
        with open(os.path.join(self.root, "data_stats.json"), "w") as f:
            json.dump(stats, f, indent=1)
        write_clips(self.rows, os.path.join(self.root, "clips.jsonl"))
        if SOURCES:
            src = os.path.join(self.root, "sources.json")
            old = json.load(open(src)) if os.path.exists(src) else {}
            old.update(SOURCES)
            with open(src, "w") as f:
                json.dump(old, f, indent=1, sort_keys=True)
        print(json.dumps(stats["total"]))
        return stats


SOURCES = {}  # repo -> dataset commit actually read; written to ROOT/sources.json


def dataset_revision(repo):
    """The commit to read: PREP_REVISIONS (a JSON file {repo: sha}, e.g. an earlier
    sources.json) pins it; otherwise the current head, resolved once and recorded."""
    if repo in SOURCES:
        return SOURCES[repo]
    pinned = os.environ.get("PREP_REVISIONS")
    if pinned:
        rev = json.load(open(pinned)).get(repo)
        if not rev:
            raise SystemExit("PREP_REVISIONS has no revision for %s" % repo)
    else:
        from huggingface_hub import HfApi
        rev = HfApi().dataset_info(repo).sha
    SOURCES[repo] = rev
    return rev


def stream(repo, config, split):
    """Rows in the dataset's own file order (no shuffling), at a fixed commit."""
    from datasets import Audio, load_dataset
    ds = load_dataset(repo, config, split=split, streaming=True, revision=dataset_revision(repo))
    return ds.cast_column("audio", Audio(decode=False))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, file=sys.stderr, flush=True)


# --- corpora (VM) ------------------------------------------------------------------------------

def build_ami(w, hours):
    """AMI headset mix: meeting_id is the session, speaker_id the speaker."""
    budget = Budget(hours, session_cap_s=hours * 3600 / 60.0, speaker_cap_s=hours * 3600 / 180.0)
    gb = GroupBuilder()
    cache = {}

    def emit(groups):
        for g in groups:
            d = g[-1]["end"] - g[0]["start"]
            if budget.take(g[0]["session"], g[0]["speaker"], d):
                audio = join_audio([cache[u["id"]] for u in g], gaps(g))
                w.add("ami", g[0]["session"], g[0]["speaker"], g, audio, "rewrite", language="en")
            for u in g:
                cache.pop(u["id"], None)

    for row in stream("edinburghcstr/ami", "ihm", "train"):
        if budget.full():
            break
        text = (row.get("text") or "").strip()
        if not text or has_tags(text):
            continue
        utt = {"id": row["audio_id"], "session": row["meeting_id"], "speaker": row["speaker_id"],
               "start": float(row["begin_time"]), "end": float(row["end_time"]), "text": text}
        if budget.by_session.get(utt["session"], 0) >= budget.session_cap_s:
            continue
        cache[utt["id"]] = decode(row["audio"])
        emit(gb.add(utt))
        # utterances left in open groups that can no longer grow are dropped by flush at the end
        if len(cache) > 2000:
            emit(gb.flush())
            cache.clear()
    emit(gb.flush())
    log("ami done, %.2f h left unfilled, dropped %s" % (budget.left / 3600, gb.dropped))


def build_earnings(w, hours, clean_hours):
    """Earnings-22 chunks: file_id is the session; no speaker field, so chunks are never joined."""
    rw = Budget(hours, session_cap_s=(hours + clean_hours) * 3600 / 80.0)
    cl = Budget(clean_hours, session_cap_s=clean_hours * 3600 / 60.0)
    for row in stream("distil-whisper/earnings22", "chunked", "test"):
        if rw.full() and cl.full():
            break
        text = " ".join((row.get("transcription") or "").split())
        if not text or has_tags(text):
            continue
        d = float(row["end_ts"]) - float(row["start_ts"])
        if not (MIN_S <= d <= MAX_S):
            continue
        sess = row["file_id"]
        utt = {"id": "%s_%s" % (sess, row["segment_id"]), "session": sess, "speaker": None,
               "start": float(row["start_ts"]), "end": float(row["end_ts"]), "text": text}
        clean = is_clean_sentence(text)
        budget = cl if clean else rw
        if budget.full() and clean and not rw.full():
            budget, clean = rw, False  # clean rows past the clean budget still train as rewrites
        audio = decode(row["audio"])
        d = len(audio) / float(SR)
        if not (MIN_S <= d <= MAX_S) or not budget.take(sess, None, d):
            continue
        w.add("earnings22_clean" if clean else "earnings22", sess, None, [utt], audio,
              "clean" if clean else "rewrite", language="en")
    log("earnings22 done, rewrite %.2f h and clean %.2f h left unfilled" % (rw.left / 3600, cl.left / 3600))


def build_libritts(w, hours):
    budget = Budget(hours, session_cap_s=hours * 3600 / 150.0)
    for row in stream("mythicinfinity/libritts_r", "clean", "train.clean.100"):
        if budget.full():
            break
        text = " ".join((row.get("text_original") or "").split())
        if not is_clean_sentence(text, min_words=6):
            continue
        spk = row["speaker_id"]
        if budget.by_session.get(spk, 0) >= budget.session_cap_s:
            continue
        audio = decode(row["audio"])
        d = len(audio) / float(SR)
        if not (MIN_S <= d <= MAX_S) or not budget.take(spk, spk, d):
            continue
        utt = {"id": row["id"], "session": spk, "speaker": spk, "start": 0.0, "end": d, "text": text}
        w.add("libritts_r", spk, spk, [utt], audio, "clean", language="en")
    log("libritts_r done, %.2f h left unfilled" % (budget.left / 3600))


class HttpRange(io.RawIOBase):
    """A seekable read-only file over HTTP range requests, so zipfile can read members of a remote
    zip without fetching the whole archive."""

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.final = r.geturl()
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        for attempt in range(3):
            req = urllib.request.Request(self.final, headers={"Range": "bytes=%d-%d" % (self.pos, end)})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise IOError("server ignored the range request")
                    data = r.read()
                break
            except urllib.error.HTTPError as e:
                # GitHub release downloads redirect to signed URLs that expire: resolve again
                if e.code not in (401, 403) or attempt == 2:
                    raise
                with urllib.request.urlopen(urllib.request.Request(self.url, method="HEAD"), timeout=60) as h:
                    self.final = h.geturl()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def build_ears(w, hours):
    import zipfile
    with urllib.request.urlopen(EARS_TRANSCRIPTS, timeout=60) as r:
        transcripts = json.loads(r.read().decode("utf-8"))
    budget = Budget(hours)
    for spk in range(1, 108):
        if budget.full():
            break
        try:
            z = zipfile.ZipFile(io.BufferedReader(HttpRange(EARS_ZIP % spk), buffer_size=1 << 20))
        except Exception as e:  # one bad zip should not stop the run
            log("ears p%03d skipped: %r" % (spk, e))
            continue
        for name in sorted(z.namelist()):
            stem = os.path.splitext(os.path.basename(name))[0]
            if not stem.endswith("_whisper"):
                continue
            text = transcripts.get(stem) or transcripts.get(stem[:-len("_whisper")])
            text = " ".join((text or "").split())
            if not text or has_number_words(text):
                continue
            audio = decode(io.BytesIO(z.read(name)))
            d = len(audio) / float(SR)
            if not (MIN_S <= d <= MAX_S) or not budget.take("p%03d" % spk, "p%03d" % spk, d):
                continue
            utt = {"id": "p%03d_%s" % (spk, stem), "session": "p%03d" % spk, "speaker": "p%03d" % spk,
                   "start": 0.0, "end": d, "text": text}
            w.add("ears", "p%03d" % spk, "p%03d" % spk, [utt], audio, "clean", language="en")
    log("ears done, %.2f h left unfilled" % (budget.left / 3600))


def build_ascend(w, hours):
    """ASCEND clips carry no times; consecutive clips of one speaker in one session are joined
    with a 0.25 s gap while under 3 s (rows are in session order)."""
    budget = Budget(hours)
    gb = GroupBuilder()
    cache = {}
    for split in ("train", "validation"):
        clock = {}
        for row in stream("CAiRE/ASCEND", "main", split):
            if budget.full():
                break
            text = " ".join((row.get("transcription") or "").split())
            if not text or has_tags(text):
                continue
            sess, spk = row["session_id"], row["original_speaker_id"]
            audio = decode(row["audio"])
            d = len(audio) / float(SR)
            t0 = clock.get((sess, spk), 0.0) + 0.25
            clock[(sess, spk)] = t0 + d
            utt = {"id": row["id"], "session": sess, "speaker": spk, "start": t0, "end": t0 + d, "text": text}
            cache[utt["id"]] = audio
            for g in gb.add(utt):
                dur = g[-1]["end"] - g[0]["start"]
                if budget.take(g[0]["session"], g[0]["speaker"], dur):
                    w.add("ascend", g[0]["session"], g[0]["speaker"], g,
                          join_audio([cache[u["id"]] for u in g], gaps(g)), "rewrite")
                for u in g:
                    cache.pop(u["id"], None)
        for g in gb.flush():
            dur = g[-1]["end"] - g[0]["start"]
            if budget.take(g[0]["session"], g[0]["speaker"], dur):
                w.add("ascend", g[0]["session"], g[0]["speaker"], g,
                      join_audio([cache[u["id"]] for u in g], gaps(g)), "rewrite")
        cache.clear()
    log("ascend done, %.2f h left unfilled, dropped %s" % (budget.left / 3600, gb.dropped))


def fetch_musan(root, max_files=0):
    """MUSAN noise/ only, extracted from the 11 GB tarball (streamed; the tarball is not kept).
    max_files > 0 stops after that many noise files (a dry run; the stream is read only up to them)."""
    dst = os.path.join(root, "musan_noise")
    done = os.path.join(dst, ".done")
    if os.path.exists(done):
        return dst
    os.makedirs(dst, exist_ok=True)
    for url in MUSAN_URLS:
        try:
            with urllib.request.urlopen(url, timeout=120) as r, tarfile.open(fileobj=r, mode="r|gz") as tf:
                got = 0
                for m in tf:
                    if got and "/noise/" not in m.name:
                        break  # noise/ is one run in the tarball (music, noise, speech): stop after it
                    if m.isfile() and "/noise/" in m.name and m.name.endswith(".wav"):
                        m.name = os.path.basename(m.name)
                        tf.extract(m, dst)
                        got += 1
                        if max_files and got >= max_files:
                            log("musan: stopped at %d noise files (--musan-max-files)" % got)
                            break
            open(done, "w").close()
            return dst
        except Exception as e:
            log("musan from %s failed: %r" % (url, e))
    raise SystemExit("could not fetch MUSAN")


def noise_files(noise_dir, split, dev_share=0.05):
    files = sorted(f for f in os.listdir(noise_dir) if f.endswith(".wav"))
    return [os.path.join(noise_dir, f) for f in files
            if (is_dev("nospeech", f, dev_share) == (split == "dev"))]


def build_nospeech(w, hours, root, seed=11, musan_max_files=0):
    """No-speech clips: 60% MUSAN noise at -65 to -30 dBFS RMS, 25% generated room tone at -75
    to -50 dBFS, 15% near-silence (dither at about -90 dBFS). 3 to 15 s each. Empty target."""
    np = _np()
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    noise_dir = fetch_musan(root, musan_max_files)
    files = sorted(f for f in os.listdir(noise_dir) if f.endswith(".wav"))
    left = hours * 3600.0
    n = 0
    while left > 0:
        n += 1
        d = rng.uniform(MIN_S, 15.0)
        u = rng.random()
        if u < 0.6:
            f = rng.choice(files)
            x = decode(os.path.join(noise_dir, f))
            if len(x) < d * SR:
                x = np.tile(x, int(d * SR / max(1, len(x))) + 1)
            off = rng.randrange(0, max(1, len(x) - int(d * SR)))
            x = x[off:off + int(d * SR)]
            level = rng.uniform(-65, -30)
            session = f
        elif u < 0.85:
            white = nprng.standard_normal(int(d * SR)).astype(np.float32)
            x = np.cumsum(white) * 0.02  # brown-ish hum, then high-passed
            x = (x - np.convolve(x, np.ones(400) / 400.0, mode="same")).astype(np.float32)
            level = rng.uniform(-75, -50)
            session = "roomtone_%d" % (n % 50)
        else:
            x = nprng.standard_normal(int(d * SR)).astype(np.float32)
            level = rng.uniform(-95, -85)
            session = "silence_%d" % (n % 50)
        rms = float(np.sqrt(np.mean(x ** 2))) or 1e-9
        x = (x * (10 ** (level / 20.0) / rms)).astype(np.float32)
        utt = {"id": "nospeech_%06d" % n, "session": session, "speaker": None, "start": 0.0, "end": d, "text": ""}
        w.add("nospeech", session, None, [utt], x, "nospeech", verbatim="", language="en")
        left -= len(x) / float(SR)
    log("nospeech done, %d clips" % n)


PARTS = ("ami", "earnings22", "libritts_r", "ears", "ascend", "nospeech")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="build the proof mix on the VM")
    ap.add_argument("--root", default="/content/data/mix")
    ap.add_argument("--only", choices=PARTS, action="append")
    ap.add_argument("--dev-share", type=float, default=0.05)
    ap.add_argument("--ami-hours", type=float, default=DEFAULT_HOURS["ami"])
    ap.add_argument("--earnings-hours", type=float, default=DEFAULT_HOURS["earnings22"])
    ap.add_argument("--earnings-clean-hours", type=float, default=DEFAULT_HOURS["earnings22_clean"])
    ap.add_argument("--libritts-hours", type=float, default=DEFAULT_HOURS["libritts_r"])
    ap.add_argument("--ears-hours", type=float, default=DEFAULT_HOURS["ears"])
    ap.add_argument("--ascend-hours", type=float, default=DEFAULT_HOURS["ascend"])
    ap.add_argument("--nospeech-hours", type=float, default=DEFAULT_HOURS["nospeech"])
    ap.add_argument("--merge", nargs="+", metavar="PART_ROOT",
                    help="merge parts built in these roots into --root, and build nothing")
    ap.add_argument("--check-clips", metavar="CLIPS_JSONL",
                    help="compare --root's manifest with an earlier clips.jsonl; build nothing")
    ap.add_argument("--musan-max-files", type=int, default=0, help="dry run: stop the MUSAN stream after N noise files")
    return ap.parse_args(argv)


def clip_key(r):
    """What a rebuild must reproduce for one clip; the text only as a hash."""
    return {"id": r["id"], "corpus": r["corpus"], "kind": r["kind"], "split": r["split"],
            "session": r["session"], "speaker": r.get("speaker"), "start": r.get("start"),
            "end": r.get("end"), "duration": r["duration"], "parts": r.get("parts"),
            "verbatim_sha1": hashlib.sha1(r["verbatim"].encode("utf-8")).hexdigest()}


def write_clips(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in sorted(rows, key=lambda r: r["id"]):
            f.write(json.dumps(clip_key(r), ensure_ascii=False, sort_keys=True) + "\n")


def check_clips(root, ref_path):
    """Compare ROOT/manifest.jsonl with a clips.jsonl from an earlier build. Exit 4 on any
    difference; prints counts only."""
    ref = {r["id"]: r for r in read_manifest(ref_path)}
    now = {r["id"]: clip_key(r) for r in read_manifest(os.path.join(root, "manifest.jsonl"))}
    c = {"reference": len(ref), "rebuilt": len(now), "same": 0, "missing": 0, "extra": 0, "differ": 0}
    for k, r in ref.items():
        if k not in now:
            c["missing"] += 1
        elif now[k] == r:
            c["same"] += 1
        else:
            c["differ"] += 1
    c["extra"] = len(set(now) - set(ref))
    print(json.dumps(c, sort_keys=True))
    if c["missing"] or c["extra"] or c["differ"]:
        sys.exit(4)
    return c


def merge(root, part_roots, dev_share):
    """One manifest (and teacher_in, data_stats) in root from parts built in separate roots, so
    the parts can be built in parallel. Clip paths are absolute and stay where they are."""
    w = Writer(root, dev_share)
    for pr in part_roots:
        for r in read_manifest(os.path.join(pr, "manifest.jsonl")):
            if r["id"] in w.ids:
                raise SystemExit("merge: duplicate id %s" % r["id"])
            w.ids.add(r["id"])
            w.rows.append(r)
    return w.save()


def read_manifest(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def main(argv=None):
    a = parse_args(argv)
    os.makedirs(a.root, exist_ok=True)
    if a.merge:
        merge(a.root, a.merge, a.dev_share)
        for pr in a.merge:  # one sources.json for the whole mix
            s = os.path.join(pr, "sources.json")
            if os.path.exists(s):
                SOURCES.update(json.load(open(s)))
        if SOURCES:
            with open(os.path.join(a.root, "sources.json"), "w") as f:
                json.dump(SOURCES, f, indent=1, sort_keys=True)
        return
    if a.check_clips:
        check_clips(a.root, a.check_clips)
        return
    parts = a.only or PARTS
    w = Writer(a.root, a.dev_share, rebuild=set(parts) if a.only else None)
    steps = {
        "ami": lambda: build_ami(w, a.ami_hours),
        "earnings22": lambda: build_earnings(w, a.earnings_hours, a.earnings_clean_hours),
        "libritts_r": lambda: build_libritts(w, a.libritts_hours),
        "ears": lambda: build_ears(w, a.ears_hours) if a.ears_hours > 0 else None,
        "ascend": lambda: build_ascend(w, a.ascend_hours),
        "nospeech": lambda: build_nospeech(w, a.nospeech_hours, a.root, musan_max_files=a.musan_max_files),
    }
    for p in parts:
        log("start %s" % p)
        steps[p]()
        w.save()  # a partial manifest after every part
    stats = w.save()
    clean_h = stats["by_kind"].get("clean", {}).get("hours", 0)
    log("clean share of hours %.3f, of clips %.3f" % (
        clean_h / max(1e-9, stats["total"]["hours"]), stats["by_kind"].get("clean", {}).get("clip_share", 0)))


if __name__ == "__main__":
    main()
    # datasets' streaming threads can keep the interpreter from exiting (seen on the VM)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
