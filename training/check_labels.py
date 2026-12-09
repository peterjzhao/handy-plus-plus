"""Check which tokens the official collator leaves as training labels.

The official DataCollatorForQwen3ASRFinetuning masks the first
len(prefix) positions of each row. The Qwen3-ASR processor pads text on the
LEFT, so in a batch of mixed lengths that mask lands on padding and the tail
of the prompt (audio tokens, chat-template tokens) stays labelled. This prints,
for one batch, how many labelled tokens per row are outside the transcript.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen3_asr_sft as sft  # noqa: E402
from transformers import AutoProcessor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model_path", required=True)
ap.add_argument("--train_file", required=True)
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--fixed", type=int, default=0, help="use the fixed collator from smoke_sft")
args = ap.parse_args()

import qwen_asr  # noqa: E402,F401  registers the Qwen3-ASR auto classes

proc = AutoProcessor.from_pretrained(args.model_path, fix_mistral_regex=True)
rows = [json.loads(line) for line in open(args.train_file)][: args.n]
pre = sft.make_preprocess_fn_prefix_only(proc)
feats = [pre(r) for r in rows]
if args.fixed:
    from smoke_sft import FixedCollator  # noqa: E402

    col = FixedCollator(processor=proc)
else:
    col = sft.DataCollatorForQwen3ASRFinetuning(processor=proc)
b = col(feats)
tok = proc.tokenizer
for i, f in enumerate(feats):
    lab = b["labels"][i]
    ids = lab[lab != -100].tolist()
    target_ids = tok(f["target"] + (tok.eos_token or ""))["input_ids"]
    print(json.dumps({
        "row": i,
        "labelled": len(ids),
        "target_tokens": len(target_ids),
        "extra_labelled": len(ids) - len(target_ids),
        "head": tok.decode(ids[:12]),
    }))
