"""Speed-measurement wrapper around the official qwen3_asr_sft.py.

Runs the official script's main() unchanged, with these patches applied from
outside:

  --freeze_audio 1   sets requires_grad=False on thinker.audio_tower.*
  --max_steps N      stops after N optimizer steps (TrainingArguments.max_steps)
  --max_seconds S    also stops once S seconds of training have passed
  --attn IMPL        passes attn_implementation=IMPL to from_pretrained
                     (the stock script passes nothing, so transformers picks sdpa)
  --metrics_out F    writes the measured numbers as JSON

It also sets eval_strategy="no" when no --eval_file is given (the stock script
always sets "steps", which only matters with an eval set).

Every other argument goes to the official script untouched.

Timing: a callback stamps time.perf_counter() after each optimizer step (after
torch.cuda.synchronize()). The first --warmup_skip steps are excluded. Audio
seconds are counted exactly from feature_attention_mask (100 mel frames per
second) of every micro-batch the trainer consumes.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import torch
from transformers import TrainerCallback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen3_asr_sft as sft  # noqa: E402

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--freeze_audio", type=int, default=0)
ap.add_argument("--max_steps", type=int, default=-1)
ap.add_argument("--max_seconds", type=float, default=0.0)
ap.add_argument("--attn", type=str, default="")
ap.add_argument("--metrics_out", type=str, default="")
ap.add_argument("--warmup_skip", type=int, default=10)
ap.add_argument("--warmup_seconds", type=float, default=0.0)
ap.add_argument("--save_final", type=int, default=0,
                help="1: also save a checkpoint at the last step (the stock script saves only every save_steps)")
OURS, REST = ap.parse_known_args()
sys.argv = [sys.argv[0]] + REST

STATE = {
    "samples": 0,
    "audio_frames": 0,
    "tokens": 0,
    "padded_tokens": 0,
    "micro_batches": 0,
    "records": [],  # (step, t, samples, audio_frames, tokens)
    "gpu_util": [],  # (t, util%, mem_used_MiB)
    "info": {},
    "losses": [],  # (step, loss)
}


# --- attention implementation -------------------------------------------------
_OrigASR = sft.Qwen3ASRModel


class _ASRShim:
    @staticmethod
    def from_pretrained(path, **kw):
        if OURS.attn:
            kw["attn_implementation"] = OURS.attn
        w = _OrigASR.from_pretrained(path, **kw)
        m = w.model
        STATE["info"]["attn_impl"] = {
            "top": getattr(m.config, "_attn_implementation", None),
            "text": getattr(m.thinker.model.config, "_attn_implementation", None),
            "audio": getattr(m.thinker.audio_tower.config, "_attn_implementation", None),
        }
        return w


sft.Qwen3ASRModel = _ASRShim

# --- training arguments ---------------------------------------------------------
_OrigTA = sft.TrainingArguments


def _training_args(**kw):
    if OURS.max_steps > 0:
        kw["max_steps"] = OURS.max_steps
    if not kw.get("do_eval"):
        kw["eval_strategy"] = "no"
    ta = _OrigTA(**kw)
    STATE["info"]["optim"] = str(ta.optim)
    STATE["info"]["batch_size"] = ta.per_device_train_batch_size
    STATE["info"]["grad_acc"] = ta.gradient_accumulation_steps
    STATE["info"]["num_workers"] = ta.dataloader_num_workers
    STATE["info"]["bf16"] = ta.bf16
    return ta


sft.TrainingArguments = _training_args


# --- GPU utilisation poller -----------------------------------------------------
def _poll_gpu(stop):
    while not stop.is_set():
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip().splitlines()[0]
            u, mem = (float(x) for x in out.split(","))
            STATE["gpu_util"].append((time.perf_counter(), u, mem))
        except Exception:
            pass
        stop.wait(2.0)


# --- final checkpoint -------------------------------------------------------------
class _SaveFinal(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.max_steps and state.global_step >= state.max_steps:
            control.should_save = True
        return control


# --- timing callback ------------------------------------------------------------
class _Timer(TrainerCallback):
    def __init__(self):
        self.t0 = None
        self.stop = threading.Event()

    def _stamp(self, step):
        torch.cuda.synchronize()
        STATE["records"].append(
            (step, time.perf_counter(), STATE["samples"], STATE["audio_frames"], STATE["tokens"])
        )

    def on_train_begin(self, args, state, control, **kw):
        torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()
        self._stamp(state.global_step)
        threading.Thread(target=_poll_gpu, args=(self.stop,), daemon=True).start()

    def on_step_end(self, args, state, control, **kw):
        self._stamp(state.global_step)
        el = time.perf_counter() - self.t0
        if state.global_step % 10 == 0:
            print(
                f"[smoke] step {state.global_step} elapsed {el:.0f}s "
                f"samples {STATE['samples']} audio_h {STATE['audio_frames'] / 100 / 3600:.3f} "
                f"peak_alloc_GB {torch.cuda.max_memory_allocated() / 1e9:.1f}",
                flush=True,
            )
        if OURS.max_seconds and el > OURS.max_seconds:
            control.should_training_stop = True

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            STATE["losses"].append((state.global_step, logs["loss"]))

    def on_train_end(self, args, state, control, **kw):
        self.stop.set()
        _write_metrics()


def _write_metrics():
    recs = STATE["records"]
    info = STATE["info"]
    out = dict(info)
    out["peak_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    out["peak_reserved_GB"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    out["steps_total"] = recs[-1][0] - recs[0][0] if recs else 0
    w = min(OURS.warmup_skip, max(len(recs) - 2, 0))
    if OURS.warmup_seconds and recs:
        w = next((i for i, r in enumerate(recs) if r[1] - recs[0][1] >= OURS.warmup_seconds), w)
    if len(recs) - w >= 2:
        a, b = recs[w], recs[-1]
        dt = b[1] - a[1]
        steps = b[0] - a[0]
        samples = b[2] - a[2]
        audio_s = (b[3] - a[3]) / 100.0
        toks = b[4] - a[4]
        out.update(
            measured_steps=steps,
            measured_seconds=round(dt, 1),
            steps_per_s=round(steps / dt, 4),
            s_per_step=round(dt / steps, 3),
            samples_per_s=round(samples / dt, 2),
            audio_hours_per_gpu_hour=round(audio_s / dt, 1),
            tokens_per_s=round(toks / dt, 0),
        )
        util = [u for (t, u, m) in STATE["gpu_util"] if a[1] <= t <= b[1]]
        if util:
            out["gpu_util_mean_pct"] = round(sum(util) / len(util), 1)
    if STATE["losses"]:
        out["loss_first"] = STATE["losses"][0]
        out["loss_last"] = STATE["losses"][-1]
    if STATE["gpu_util"]:
        out["nvidia_smi_max_mem_used_GB"] = round(max(m for _, _, m in STATE["gpu_util"]) / 1024, 2)
    if STATE["micro_batches"]:
        out["mean_tokens_per_sample"] = round(STATE["tokens"] / STATE["samples"], 1)
        out["padding_fraction"] = round(1 - STATE["tokens"] / STATE["padded_tokens"], 3)
        out["mean_clip_s_seen"] = round(STATE["audio_frames"] / 100 / STATE["samples"], 2)
    print("[smoke] METRICS " + json.dumps(out), flush=True)
    if OURS.metrics_out:
        with open(OURS.metrics_out, "w") as f:
            json.dump(out, f, indent=2)


# --- trainer subclass -------------------------------------------------------------
_OrigTrainer = sft.CastFloatInputsTrainer


class SmokeTrainer(_OrigTrainer):
    def __init__(self, *a, **kw):
        model = kw["model"]
        audio_names = [n for n, _ in model.named_parameters() if n.startswith("thinker.audio_tower.")]
        if OURS.freeze_audio:
            for n, p in model.named_parameters():
                if n.startswith("thinker.audio_tower."):
                    p.requires_grad_(False)
        params = list(model.named_parameters())
        STATE["info"]["params_total"] = sum(p.numel() for _, p in params)
        STATE["info"]["params_audio_tower"] = sum(
            p.numel() for n, p in params if n.startswith("thinker.audio_tower.")
        )
        STATE["info"]["params_trainable"] = sum(p.numel() for _, p in params if p.requires_grad)
        STATE["info"]["freeze_audio"] = bool(OURS.freeze_audio)
        STATE["info"]["audio_tower_tensors"] = len(audio_names)
        try:
            import flash_attn  # noqa: F401

            STATE["info"]["flash_attn_installed"] = flash_attn.__version__
        except Exception:
            STATE["info"]["flash_attn_installed"] = None
        print("[smoke] INFO " + json.dumps(STATE["info"]), flush=True)
        kw["callbacks"] = list(kw.get("callbacks") or []) + [_Timer()] + ([_SaveFinal()] if OURS.save_final else [])
        super().__init__(*a, **kw)

    def training_step(self, model, inputs, *a, **kw):
        # inputs are still on CPU here, so these sums cost no GPU sync.
        fam = inputs.get("feature_attention_mask")
        am = inputs.get("attention_mask")
        STATE["micro_batches"] += 1
        STATE["samples"] += int(inputs["input_ids"].shape[0])
        if fam is not None:
            STATE["audio_frames"] += int(fam.sum())
        if am is not None:
            STATE["tokens"] += int(am.sum())
            STATE["padded_tokens"] += int(am.numel())
        return super().training_step(model, inputs, *a, **kw)


sft.CastFloatInputsTrainer = SmokeTrainer


# --- label-mask fix (opt-in) -----------------------------------------------------
class FixedCollator(sft.DataCollatorForQwen3ASRFinetuning):
    """Same as the official collator, but masks the prompt correctly when the
    processor pads on the left: per row, everything up to the end of the
    prompt counted from the row's first real token is -100."""

    def __call__(self, features):
        # Copy of the official __call__ with only the masking loop changed.
        prefix_texts = [f["prefix_text"] for f in features]
        targets = [f["target"] for f in features]
        eos = self.processor.tokenizer.eos_token or ""
        full_texts = [p + t + eos for p, t in zip(prefix_texts, targets)]
        audios = [sft.load_audio(f["audio"], sr=self.sampling_rate) for f in features]
        full = self.processor(text=full_texts, audio=audios, return_tensors="pt", padding=True, truncation=False)
        pre = self.processor(text=prefix_texts, audio=audios, return_tensors="pt", padding=True, truncation=False)
        plens = pre["attention_mask"].sum(dim=1).tolist()
        am = full["attention_mask"]
        labels = full["input_ids"].clone()
        for i, pl in enumerate(plens):
            real = am[i].nonzero().flatten()
            labels[i, am[i] == 0] = -100
            labels[i, real[:pl]] = -100
        full["labels"] = labels
        return full


if os.environ.get("SMOKE_FIX_LABELS") == "1":
    sft.DataCollatorForQwen3ASRFinetuning = FixedCollator

if __name__ == "__main__":
    t_start = time.perf_counter()
    sft.main()
    print(f"[smoke] wall_s {time.perf_counter() - t_start:.0f}", flush=True)
