#!/usr/bin/env python3
"""Arm R, part 2: fine-tune a small text model to rewrite the stock recogniser's output.

    python3 training/train_rewriter.py --train /content/data/mix/train_R.jsonl \
        --dev /content/data/mix/dev_R.jsonl --out /content/out_R [--max_steps 50]

Decided for E5: Qwen/Qwen3-0.6B, full fine-tune, bf16 autocast over fp32 master weights (AdamW
state for 0.6B is about 10 GB with the weights and grads, which fits the L4). Input is the chat
`build_jsonl.py build --arms R` writes: system = R_SYSTEM plus the term string, user = the
recognised text, assistant = the rewrite. Loss is on the assistant turn only (its text and the
end-of-turn token). The chat template is applied with enable_thinking=False, as at inference.

Writes the model and tokenizer to --out, and --metrics_out (default <out>/metrics.json): steps,
seconds, tokens trained, train loss by step, dev loss at the end, peak GPU memory.
"""

import argparse
import json
import math
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(path):
    """Text-only causal LM. Qwen3.5 checkpoints are image-text models; AutoModelForCausalLM loads
    their language model alone in recent transformers. Falls back to the image-text class."""
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32), "causal_lm"
    except (ValueError, KeyError) as e:
        print("AutoModelForCausalLM failed (%s); trying AutoModelForImageTextToText" % e, flush=True)
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32), "image_text"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode(tok, msgs, max_len):
    """input ids and labels; labels are -100 everywhere but the assistant turn."""
    if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
        raise ValueError("messages must be system, user, assistant")
    prompt = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(msgs[2]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    ids = (p_ids + t_ids)[:max_len]
    labels = ([-100] * len(p_ids) + t_ids)[:max_len]
    return ids, labels


def batches(rows, batch_size, pad_id, rng, shuffle=True):
    order = list(range(len(rows)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [rows[j] for j in order[i:i + batch_size]]
        n = max(len(ids) for ids, _ in chunk)
        x = torch.full((len(chunk), n), pad_id, dtype=torch.long)
        y = torch.full((len(chunk), n), -100, dtype=torch.long)
        m = torch.zeros((len(chunk), n), dtype=torch.long)
        for k, (ids, lab) in enumerate(chunk):
            x[k, :len(ids)] = torch.tensor(ids)
            y[k, :len(lab)] = torch.tensor(lab)
            m[k, :len(ids)] = 1
        yield x, y, m


def dev_loss(model, rows, bs, pad_id, dev):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y, m in batches(rows, bs, pad_id, None, shuffle=False):
            x, y, m = x.to(dev), y.to(dev), m.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                out = model(input_ids=x, attention_mask=m, labels=y)
            k = int((y[:, 1:] != -100).sum())
            tot += float(out.loss) * k
            n += k
    model.train()
    return tot / max(1, n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after N optimizer steps (0: epochs)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_acc", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--metrics_out")
    a = ap.parse_args(argv)

    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    train = [encode(tok, r["messages"], a.max_len) for r in read_jsonl(a.train)]
    devset = [encode(tok, r["messages"], a.max_len) for r in read_jsonl(a.dev)] if a.dev else []
    model, kind = load_model(a.model)
    model = model.to(dev)
    print("loaded %s as %s, %.0fM parameters" % (a.model, kind, sum(p.numel() for p in model.parameters()) / 1e6),
          flush=True)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))

    per_epoch = math.ceil(len(train) / a.batch_size / a.grad_acc)
    total = a.max_steps or max(1, int(per_epoch * a.epochs))
    warm = max(1, int(total * a.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))

    m = {"model": a.model, "loaded_as": kind, "train_rows": len(train), "dev_rows": len(devset), "total_steps": total,
         "batch_size": a.batch_size, "grad_acc": a.grad_acc, "lr": a.lr, "loss": []}
    if devset:
        m["dev_loss_start"] = dev_loss(model, devset, a.batch_size, pad_id, dev)
    step, micro, tokens, t0 = 0, 0, 0, time.time()
    model.train()
    while step < total:
        for x, y, msk in batches(train, a.batch_size, pad_id, rng):
            x, y, msk = x.to(dev), y.to(dev), msk.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = model(input_ids=x, attention_mask=msk, labels=y).loss / a.grad_acc
            loss.backward()
            tokens += int((y != -100).sum())
            micro += 1
            if micro % a.grad_acc:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or step == 1:
                lv = float(loss) * a.grad_acc
                m["loss"].append([step, round(lv, 4)])
                print("step %d/%d loss %.4f %.0fs" % (step, total, lv, time.time() - t0), flush=True)
            if step >= total:
                break
    m["seconds"] = round(time.time() - t0, 1)
    m["steps"] = step
    m["target_tokens"] = tokens
    if devset:
        m["dev_loss_end"] = dev_loss(model, devset, a.batch_size, pad_id, dev)
    if dev == "cuda":
        m["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    os.makedirs(a.out, exist_ok=True)
    model.config.use_cache = True
    model.to(torch.bfloat16).save_pretrained(a.out)
    tok.save_pretrained(a.out)
    path = a.metrics_out or os.path.join(a.out, "metrics.json")
    with open(path, "w") as f:
        json.dump(m, f, indent=1)
    print(json.dumps({k: v for k, v in m.items() if k != "loss"}), flush=True)


if __name__ == "__main__":
    main()
