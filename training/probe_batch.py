"""Find the largest per-device batch that fits, worst case.

Loads Qwen3-ASR the way qwen3_asr_sft.py does (bf16), builds batches from the
LONGEST clips in the train JSONL (so padding is worst case), and for each batch
size runs forward + backward + one fused AdamW step, recording peak allocated
memory. Stops a mode at the first OOM. Runs once with everything trainable and
once with thinker.audio_tower frozen.
"""

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen3_asr_sft as sft  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model_path", required=True)
ap.add_argument("--train_file", required=True)
ap.add_argument("--sizes", default="32,48,64,96,128")
ap.add_argument("--attn", default="")
ap.add_argument("--out", default="")
args = ap.parse_args()

kw = {"dtype": torch.bfloat16, "device_map": None}
if args.attn:
    kw["attn_implementation"] = args.attn
w = sft.Qwen3ASRModel.from_pretrained(args.model_path, **kw)
model, processor = w.model, w.processor
sft.patch_outer_forward(model)
model.cuda().train()

rows = [json.loads(line) for line in open(args.train_file)]
import soundfile as sf  # noqa: E402

rows.sort(key=lambda r: sf.info(r["audio"]).duration, reverse=True)
pre = sft.make_preprocess_fn_prefix_only(processor)
feats = [pre(r) for r in rows]
collator = sft.DataCollatorForQwen3ASRFinetuning(processor=processor)
sizes = [int(s) for s in args.sizes.split(",")]
results = {}

for mode in ("full", "frozen_audio"):
    for n, p in model.named_parameters():
        p.requires_grad_(not (mode == "frozen_audio" and n.startswith("thinker.audio_tower.")))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-7, fused=True)
    results[mode] = {}
    for b in sizes:
        batch = collator(feats[:b])
        batch = {k: v.cuda() for k, v in batch.items()}
        batch["input_features"] = batch["input_features"].to(torch.bfloat16)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            gb = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            results[mode][b] = gb
            print(f"[probe] {mode} batch {b} peak_alloc_GB {gb}", flush=True)
        except torch.OutOfMemoryError:
            results[mode][b] = "OOM"
            print(f"[probe] {mode} batch {b} OOM", flush=True)
            del batch
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            break
        del batch, loss
    del opt
    torch.cuda.empty_cache()

results["longest_clip_s"] = round(sf.info(rows[0]["audio"]).duration, 2)
print("[probe] RESULT " + json.dumps(results), flush=True)
if args.out:
    json.dump(results, open(args.out, "w"), indent=2)
