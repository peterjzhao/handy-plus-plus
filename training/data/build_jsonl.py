"""Join the pieces into training files for both arms, and validate every line.

Inputs in --root (all written by the other scripts):
  manifest.jsonl     prepare_corpora.py   id, kind, split, session, audio, duration, verbatim, target
  rewrites.jsonl     teacher.py           id, rewrite (error lines dropped)
  terms.jsonl        make_terms.py        id, terms, prompt
  aug.jsonl          augment.py           id, audio (optional: without it the original audio is used)
  recognised.jsonl   the hook below       id, recognised (arm R only)

Outputs in --root:
  train_U.jsonl, dev_U.jsonl   arm U, the official qwen3_asr_sft.py format:
      {"id", "audio": "/abs/clip.wav", "text": "language English<asr_text>The rewrite.",
       "prompt": "<terms joined by single spaces>"}
      No speech: "language None<asr_text>" (what Qwen3-ASR emits for empty audio, qwen_asr
      parse_asr_output). The language tag is Chinese when Chinese characters are at least half of
      what was said (characters against Latin words), else English. The official script drops
      the extra "id" column.
  train_R.jsonl, dev_R.jsonl   arm R, chat-format text pairs for a small rewriter:
      {"id", "messages": [{"role": "system", "content": R_SYSTEM + terms},
                          {"role": "user", "content": "<stock recogniser output>"},
                          {"role": "assistant", "content": "<rewrite>"}]}
  build_stats.json             counts, shares, drops and the clip length distribution.

    # arm R needs the stock recogniser's text over the same (augmented) audio with the same terms:
    python3 training/data/build_jsonl.py recognise --root /content/data/mix \
        --model /content/models/Qwen3-ASR-1.7B [--vllm]           # the hook; not run by this worker
    python3 training/data/build_jsonl.py build --root /content/data/mix [--arms U R]

Standard library for `build`; `recognise` needs the qwen-asr package (vm_setup.sh installs 0.0.6).
"""

import argparse
import json
import os
import re
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
EVAL = os.path.join(REPO, "eval")
if EVAL not in sys.path:
    sys.path.insert(0, EVAL)
import textnorm as tn  # noqa: E402

SR = 16000
MIN_S, MAX_S = 3.0, 28.0
MAX_TERMS = 40
R_SYSTEM = ("Rewrite this dictation as the text to paste, following the rewrite rules. "
            "Terms on screen: ")
_TEXT_RE = re.compile(r"^language (English|Chinese|None)<asr_text>(.*)$", re.S)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def language_tag(said):
    if tn.is_blank(said):
        return "None"
    cjk, lat = tn.cjk_count(said), len(tn.latin_words(said))
    return "Chinese" if cjk and cjk >= lat else "English"


def u_text(said, target):
    if tn.is_blank(target):
        return "language None<asr_text>"
    return "language %s<asr_text>%s" % (language_tag(said), target)


def wav_info(path):
    with wave.open(path, "rb") as w:
        return w.getframerate(), w.getnchannels(), w.getnframes() / float(w.getframerate())


def validate_prompt(p):
    if not isinstance(p, str):
        raise ValueError("prompt is not a string")
    if p != p.strip() or "  " in p or "\n" in p:
        raise ValueError("prompt not joined by single spaces")
    if p and len(p.split(" ")) > MAX_TERMS:
        raise ValueError("prompt has more than %d terms" % MAX_TERMS)


def validate_u(line, check_audio=True):
    for k in ("audio", "text", "prompt"):
        if k not in line:
            raise ValueError("%s: missing %s" % (line.get("id"), k))
    m = _TEXT_RE.match(line["text"])
    if not m:
        raise ValueError("%s: text does not start with a language tag" % line.get("id"))
    lang, target = m.groups()
    if (lang == "None") != (target == ""):
        raise ValueError("%s: language None must go with empty text and only then" % line.get("id"))
    if target != target.strip() or "\n" in target:
        raise ValueError("%s: target has edge spaces or a line break" % line.get("id"))
    validate_prompt(line["prompt"])
    if check_audio:
        if not os.path.isabs(line["audio"]) or not os.path.exists(line["audio"]):
            raise ValueError("%s: audio missing %s" % (line.get("id"), line["audio"]))
        sr, ch, dur = wav_info(line["audio"])
        if sr != SR or ch != 1:
            raise ValueError("%s: audio is not 16 kHz mono" % line.get("id"))
        if not (MIN_S - 0.01 <= dur <= MAX_S + 0.01):
            raise ValueError("%s: audio is %.2f s" % (line.get("id"), dur))


def validate_r(line):
    msgs = line.get("messages")
    if not isinstance(msgs, list) or [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
        raise ValueError("%s: messages must be system, user, assistant" % line.get("id"))
    if not all(isinstance(m.get("content"), str) for m in msgs):
        raise ValueError("%s: non-string content" % line.get("id"))
    if not msgs[0]["content"].startswith(R_SYSTEM):
        raise ValueError("%s: system message changed" % line.get("id"))
    validate_prompt(msgs[0]["content"][len(R_SYSTEM):])
    if "\n" in msgs[2]["content"]:
        raise ValueError("%s: line break in target" % line.get("id"))


def r_line(item_id, prompt, recognised, target):
    return {"id": item_id, "messages": [
        {"role": "system", "content": R_SYSTEM + prompt},
        {"role": "user", "content": " ".join((recognised or "").split())},
        {"role": "assistant", "content": target}]}


def targets(manifest, rewrites, drops):
    out = {}
    for m in manifest:
        if m["kind"] in ("clean", "nospeech"):
            out[m["id"]] = m["target"]
            continue
        r = rewrites.get(m["id"])
        if r is None:
            drops["no_rewrite"] += 1
        elif r.get("error") or not isinstance(r.get("rewrite"), str):
            drops["teacher_error"] += 1
        else:
            out[m["id"]] = r["rewrite"].strip()
    return out


def length_stats(ds):
    d = sorted(ds)
    if not d:
        return {"clips": 0}
    bins = [(3, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 28.0001)]
    return {"clips": len(d), "hours": round(sum(d) / 3600.0, 3), "mean_s": round(sum(d) / len(d), 2),
            "median_s": round(d[len(d) // 2], 2), "p90_s": round(d[int(0.9 * (len(d) - 1))], 2),
            "max_s": round(d[-1], 2),
            "histogram": {"%g-%g" % (a, min(b, 28)): sum(1 for x in d if a <= x < b) for a, b in bins}}


def build(root, arms=("U", "R"), check_audio=True):
    manifest = read_jsonl(os.path.join(root, "manifest.jsonl"))
    rewrites = {r["id"]: r for r in read_jsonl(os.path.join(root, "rewrites.jsonl"))}
    terms = {r["id"]: r for r in read_jsonl(os.path.join(root, "terms.jsonl"))}
    aug_path = os.path.join(root, "aug.jsonl")
    aug = {r["id"]: r for r in read_jsonl(aug_path)} if os.path.exists(aug_path) else {}
    rec = {}
    if "R" in arms:
        rec_path = os.path.join(root, "recognised.jsonl")
        if not os.path.exists(rec_path):
            raise SystemExit("arm R needs %s: run `build_jsonl.py recognise` first" % rec_path)
        rec = {r["id"]: r for r in read_jsonl(rec_path)}
    split_of = {}
    for m in manifest:
        k = (m["corpus"], m["session"])
        if split_of.setdefault(k, m["split"]) != m["split"]:
            raise SystemExit("session %s/%s is in train and dev" % k)

    drops = {"no_rewrite": 0, "teacher_error": 0, "no_terms": 0, "no_recognised": 0}
    tg = targets(manifest, rewrites, drops)
    files = {(arm, s): [] for arm in arms for s in ("train", "dev")}
    kept = []
    for m in manifest:
        if m["id"] not in tg:
            continue
        t = terms.get(m["id"])
        if t is None:
            drops["no_terms"] += 1
            continue
        target = tg[m["id"]]
        audio = aug.get(m["id"], {}).get("audio", m["audio"])
        if "U" in arms:
            line = {"id": m["id"], "audio": audio, "text": u_text(m["verbatim"], target), "prompt": t["prompt"]}
            validate_u(line, check_audio)
            files[("U", m["split"])].append(line)
        if "R" in arms:
            r = rec.get(m["id"])
            if r is None or r.get("error"):
                drops["no_recognised"] += 1
            else:
                line = r_line(m["id"], t["prompt"], r.get("recognised", ""), target)
                validate_r(line)
                files[("R", m["split"])].append(line)
        kept.append((m, target))

    for (arm, split), lines in files.items():
        with open(os.path.join(root, "%s_%s.jsonl" % (split, arm)), "w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def share(pred):
        n = [x for x in kept if pred(x)]
        return {"clips": len(n), "clip_share": round(len(n) / float(max(1, len(kept))), 4),
                "hours": round(sum(m["duration"] for m, _ in n) / 3600.0, 3)}

    stats = {
        "lines": {"%s_%s" % (s, a): len(v) for (a, s), v in files.items()},
        "drops": drops,
        "clean": share(lambda x: x[0]["kind"] == "clean"),
        "nospeech": share(lambda x: x[0]["kind"] == "nospeech"),
        "teacher_left_unchanged": share(
            lambda x: x[0]["kind"] == "rewrite" and tn.compact(x[0]["verbatim"]) == tn.compact(x[1])),
        "chinese_tag": share(lambda x: language_tag(x[0]["verbatim"]) == "Chinese"),
        "empty_prompt": share(lambda x: terms[x[0]["id"]]["prompt"] == ""),
        "train_lengths": length_stats([m["duration"] for m, _ in kept if m["split"] == "train"]),
        "dev_lengths": length_stats([m["duration"] for m, _ in kept if m["split"] == "dev"]),
    }
    with open(os.path.join(root, "build_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({"lines": stats["lines"], "drops": drops}))
    return stats


# --- the stock recogniser hook (arm R) ----------------------------------------------------

def recognise(root, model, use_vllm=False, batch=32, limit=None):
    """Runs stock Qwen3-ASR over the clips (augmented audio when present) with each clip's term
    string as context, as the app would, and writes ROOT/recognised.jsonl. Not run by the Data
    worker. qwen-asr API (0.0.6): Qwen3ASRModel.from_pretrained(path, dtype=..., device_map=...,
    max_inference_batch_size=...) or Qwen3ASRModel.LLM(model=path, ...) for vLLM (needs
    vllm==0.14.0); .transcribe(audio=[paths], context=[strings]) returns objects with .text and
    .language; empty audio gives text "". Resumable: ids already written are skipped."""
    import torch
    from qwen_asr import Qwen3ASRModel
    manifest = read_jsonl(os.path.join(root, "manifest.jsonl"))
    terms = {r["id"]: r for r in read_jsonl(os.path.join(root, "terms.jsonl"))}
    aug_path = os.path.join(root, "aug.jsonl")
    aug = {r["id"]: r for r in read_jsonl(aug_path)} if os.path.exists(aug_path) else {}
    out_path = os.path.join(root, "recognised.jsonl")
    done = {r["id"] for r in read_jsonl(out_path)} if os.path.exists(out_path) else set()
    todo = [m for m in manifest if m["id"] in terms and m["id"] not in done][:limit]
    if use_vllm:
        asr = Qwen3ASRModel.LLM(model=model, max_inference_batch_size=batch, max_new_tokens=512,
                                gpu_memory_utilization=0.85)
    else:
        asr = Qwen3ASRModel.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda:0",
                                            max_inference_batch_size=batch, max_new_tokens=512)
    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            audio = [aug.get(m["id"], {}).get("audio", m["audio"]) for m in chunk]
            ctx = [terms[m["id"]]["prompt"] for m in chunk]
            res = asr.transcribe(audio=audio, context=ctx)
            for m, r in zip(chunk, res):
                f.write(json.dumps({"id": m["id"], "recognised": r.text, "language": r.language},
                                   ensure_ascii=False) + "\n")
            f.flush()
            print("%d/%d" % (min(i + batch, len(todo)), len(todo)), file=sys.stderr, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="training files for arms U and R")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", default="/content/data/mix")
    b.add_argument("--arms", nargs="+", default=["U", "R"], choices=["U", "R"])
    b.add_argument("--no-check-audio", action="store_true")
    r = sub.add_parser("recognise")
    r.add_argument("--root", default="/content/data/mix")
    r.add_argument("--model", required=True)
    r.add_argument("--vllm", action="store_true")
    r.add_argument("--batch", type=int, default=32)
    r.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.root, tuple(a.arms), not a.no_check_audio)
    else:
        recognise(a.root, a.model, a.vllm, a.batch, a.limit)


if __name__ == "__main__":
    main()
