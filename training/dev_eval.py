#!/usr/bin/env python3
"""Dev-slice outputs of the three systems, in the format eval/score.py reads.

    # system Python (qwen-asr): the test set, the stock recogniser and arm U
    python3 training/dev_eval.py asr --root R --out DIR --u_model /content/out_U/final [--n 300]
    # the rewriter's environment: arm R over the stock recogniser's text
    /content/venv-r/bin/python training/dev_eval.py rewrite --root R --out DIR --r_model /content/out_R
    # then, anywhere:
    python3 eval/score.py DIR/testset --system stock=DIR/stock.jsonl --system U=DIR/U.jsonl \
        --system R=DIR/R.jsonl --system teacher=DIR/teacher.jsonl --out DIR/score --judge none

The slice: up to --n clips that are in both dev_U.jsonl and dev_R.jsonl, chosen by a hash of the
id (the same clips on every rerun). Each system sees the same audio (augmented where augment.py
changed it) and the same term string, as at training time.

DIR/testset/manifest.jsonl  {id, reviewed, corrected_text (what was said), terms, language,
                             raw_text (stock recogniser), wav}; labels.jsonl marks clean items.
DIR/stock.jsonl, U.jsonl, R.jsonl, teacher.jsonl   {id, output}; teacher is the training target.
Scores against these are provisional: the targets are teacher text, not the owner's corrections.
"""

import argparse
import hashlib
import json
import os
import re
import sys

TEXT_RE = re.compile(r"^language (English|Chinese|None)<asr_text>(.*)$", re.S)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def pick(root, n, split="dev"):
    u = {r["id"]: r for r in read_jsonl(os.path.join(root, "%s_U.jsonl" % split))}
    r = {x["id"]: x for x in read_jsonl(os.path.join(root, "%s_R.jsonl" % split))}
    ids = sorted(set(u) & set(r), key=lambda i: hashlib.md5(i.encode()).hexdigest())[:n]
    return [(i, u[i], r[i]) for i in sorted(ids)]


def asr(a):
    import torch
    from qwen_asr import Qwen3ASRModel
    os.makedirs(os.path.join(a.out, "testset"), exist_ok=True)
    man = {m["id"]: m for m in read_jsonl(os.path.join(a.root, "manifest.jsonl"))}
    terms = {t["id"]: t for t in read_jsonl(os.path.join(a.root, "terms.jsonl"))}
    rec = {x["id"]: x for x in read_jsonl(os.path.join(a.root, "recognised.jsonl"))}
    chosen = pick(a.root, a.n, a.split)
    tests, labels, stock, teacher = [], [], [], []
    for i, u, r in chosen:
        m = man[i]
        tests.append({"id": i, "reviewed": True, "corrected_text": m["verbatim"],
                      "terms": terms[i]["terms"], "language": None, "raw_text": rec[i]["recognised"],
                      "wav": u["audio"]})
        labels.append({"id": i, "clean": m["kind"] == "clean"})
        stock.append({"id": i, "output": rec[i]["recognised"]})
        teacher.append({"id": i, "output": TEXT_RE.match(u["text"]).group(2)})
    write_jsonl(os.path.join(a.out, "testset", "manifest.jsonl"), tests)
    write_jsonl(os.path.join(a.out, "testset", "labels.jsonl"), labels)
    write_jsonl(os.path.join(a.out, "stock.jsonl"), stock)
    write_jsonl(os.path.join(a.out, "teacher.jsonl"), teacher)
    if a.u_model:
        model = Qwen3ASRModel.from_pretrained(a.u_model, dtype=torch.bfloat16, device_map="cuda:0",
                                              max_inference_batch_size=a.batch, max_new_tokens=512)
        out = []
        for k in range(0, len(chosen), a.batch):
            chunk = chosen[k:k + a.batch]
            res = model.transcribe(audio=[u["audio"] for _, u, _ in chunk],
                                   context=[u["prompt"] for _, u, _ in chunk])
            out += [{"id": i, "output": x.text} for (i, _, _), x in zip(chunk, res)]
        write_jsonl(os.path.join(a.out, "U.jsonl"), out)
    print(json.dumps({"clips": len(chosen), "clean": sum(l["clean"] for l in labels),
                      "U": bool(a.u_model)}))


def rewrite(a):
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train_rewriter import load_model
    tok = AutoTokenizer.from_pretrained(a.r_model)
    tok.padding_side = "left"
    model, _ = load_model(a.r_model)
    model = model.to(torch.bfloat16).to("cuda").eval()
    chosen = pick(a.root, a.n, a.split)
    out = []
    for k in range(0, len(chosen), a.batch):
        chunk = chosen[k:k + a.batch]
        prompts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False) for _, _, r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=256, do_sample=False)
        for (i, _, _), g in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
            text = tok.decode(g, skip_special_tokens=True)
            text = re.sub(r"^<think>\s*</think>\s*", "", text.strip()).strip()
            out.append({"id": i, "output": text})
    write_jsonl(os.path.join(a.out, "R.jsonl"), out)
    print(json.dumps({"clips": len(out)}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["asr", "rewrite"])
    ap.add_argument("--root", default="/content/data/mix")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--split", default="dev", help="dev; train only to test this script")
    ap.add_argument("--u_model")
    ap.add_argument("--r_model")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    asr(a) if a.cmd == "asr" else rewrite(a)


if __name__ == "__main__":
    main()
