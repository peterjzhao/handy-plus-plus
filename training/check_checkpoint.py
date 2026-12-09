"""Load a fine-tuned checkpoint and transcribe held-out clips with and without
a prompt (the system message the app fills with on-screen terms)."""

import argparse
import json

import torch
from qwen_asr import Qwen3ASRModel

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--holdout", default="/content/data/holdout.jsonl")
ap.add_argument("--n", type=int, default=2)
args = ap.parse_args()

m = Qwen3ASRModel.from_pretrained(args.ckpt, dtype=torch.bfloat16, device_map="cuda:0")
rows = [json.loads(line) for line in open(args.holdout)][: args.n]
for r in rows:
    ref = r["text"].split("<asr_text>", 1)[1]
    plain = m.transcribe(audio=r["audio"])[0]
    prompted = m.transcribe(audio=r["audio"], context=r["prompt"])[0]
    print(json.dumps({
        "ref": ref,
        "no_prompt": {"language": plain.language, "text": plain.text},
        "with_prompt": {"language": prompted.language, "text": prompted.text},
    }), flush=True)
