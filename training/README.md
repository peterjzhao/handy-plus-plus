# Qwen3-ASR 1.7B training smoke test (Colab)

On 2026-12-08, Colab refused the H100 (HTTP 400, no entitlement) and the A100
(HTTP 503, no capacity). These scripts ran end to end on an L4 instead, which
checked correctness only. Speed on an H100 or A100 is still unmeasured.

- `qwen3_asr_sft.py`: the official script (QwenLM/Qwen3-ASR @ 7c6daf7, Apache 2.0), unchanged apart
  from a provenance comment.
- `smoke_sft.py`: wrapper that runs it with `--freeze_audio`, `--max_steps`,
  `--max_seconds`, `--attn` and writes timing and memory numbers to `--metrics_out`.
  `SMOKE_FIX_LABELS=1` swaps in the fixed collator (see below).
- `check_labels.py`: prints which tokens a batch actually trains on.
- `make_smoke_data.py`: about 3 h of LibriSpeech dev-clean as JSONL with a 40-word prompt per clip.
- `probe_batch.py`: largest batch that fits (longest clips), full and frozen encoder.
- `check_checkpoint.py`: transcribe held-out clips with and without a prompt.
- `vm_setup.sh`, `launch.sh`: VM setup, and starting a run detached.

## Known problems in the official script

- Label mask bug: the processor pads text on the left, but the collator
  masks the first `len(prefix)` positions. In any batch of mixed lengths,
  every row except the longest trains on its system prompt and audio
  placeholder tokens. `check_labels.py` shows about 160 extra labelled tokens per
  row. The first-step loss was 9.3 with the bug and 2.3 with the fix. Use `SMOKE_FIX_LABELS=1`.
- `--model_path` must be a local directory. With a repo id, the checkpoint
  callback copies no processor files.
- No `attn_implementation` is passed, so it runs on sdpa, not FlashAttention 2.
- On Python 3.13, accelerate's `gc.collect()` prints harmless `BufferError` noise.

## Operations (measured 2026-12-08)

- A `setsid nohup` job outlives the local `colab ssh` being killed.
- An L4 session whose kernel was never used, with only a CPU-only shell loop
  running, was reclaimed 21 to 23 min after the last client contact (35 min
  after it started). Two CPU sessions, one with an idle kernel and one with a
  busy kernel, both survived 36 min. A GPU run with a busy GPU and no client
  contact is untested: watch `colab sessions` on the first real run.
- `colab download` of 200 MB took 22.7 s (8.8 MB/s), checksum OK.

## L4 speed (E2b, 2026-12-08, label fix on, sdpa, bf16)

| Run | Batch | Window | Audio h per GPU-h | Audio h per unit (2.73/h) | Peak alloc |
|---|---|---|---|---|---|
| Encoder frozen | 2 | 170 s, 411 steps | 36.4 | 13.3 | 17.6 GB |
| All trainable | 2 | 240 s, 462 steps | 28.6 | 10.5 | 19.8 GB |

With the encoder frozen, batch 4 ran out of memory at step 97 on a batch of long clips (max 32 s).

## Rerun

```bash
W=training   # from the worktree root
S=<transcribe.cpp>/scripts
rm -rf /tmp/stage && mkdir -p /tmp/stage/conv/lib && cp -R $W /tmp/stage/ \
  && cp $S/convert-qwen3_asr.py /tmp/stage/conv/ \
  && cp $S/lib/__init__.py $S/lib/gguf_common.py $S/lib/hf_source.py /tmp/stage/conv/lib/ \
  && tar -czf /tmp/stage/training.tgz -C /tmp/stage training conv

colab usage
colab new -s handy-smoke --gpu H100        # or A100
colab upload -s handy-smoke /tmp/stage/training.tgz /content/training.tgz
colab ssh -s handy-smoke -- 'cd /content && tar xzf training.tgz && bash training/vm_setup.sh' </dev/null

M=/content/models/Qwen3-ASR-1.7B; D=/content/data/train.jsonl
# Launch with launch.sh. A compound `a && b &` keeps the ssh open; a single
# redirected `setsid nohup cmd >log 2>&1 </dev/null &` returns at once.
colab ssh -s handy-smoke -- "SMOKE_FIX_LABELS=1 bash /content/training/launch.sh run_b --freeze_audio 1 \
  --model_path $M --train_file $D --output_dir /content/out_b \
  --batch_size 32 --grad_acc 4 --max_steps 150 --max_seconds 900 --save_strategy no" </dev/null
colab ssh -s handy-smoke -- tail -n 3 /content/logs/run_b.log </dev/null   # poll
colab ssh -s handy-smoke -- cat /content/logs/run_b.json </dev/null        # result
# run_a: the same without --freeze_audio 1
colab ssh -s handy-smoke -- 'cd /content/training && python probe_batch.py --model_path '$M' --train_file '$D </dev/null

# GGUF on the VM (needs: uv pip install --system gguf)
colab ssh -s handy-smoke -- 'cd /content/conv && python convert-qwen3_asr.py /content/out_b/checkpoint-N /content/out_b/ft-BF16.gguf --repo-id Qwen/Qwen3-ASR-1.7B' </dev/null

colab stop -s handy-smoke && colab sessions && colab usage
```

## E5 proof run (second session)

`run_proof.sh` is the whole run as one detached chain on a fresh L4: setup, the mix rebuilt at
the first build's dataset commits and checked clip by clip, the Mac's rewrites imported through
the teacher's checks, terms, noise, JSONL, arm U (Qwen3-ASR 1.7B, decoder only, batch 2, label
fix, one epoch), the stock recogniser pass, arm R (Qwen3.5-0.8B, full fine-tune, one epoch), dev
outputs of the three systems, and GGUF files of both arms. Each stage writes
`/content/proof/<stage>.done` and is skipped on a rerun; a failure stops the chain.

```bash
S=handy-proof; O=$REPO/training/out   # REPO: this checkout
python3 training/data/make_bundle.py --out /tmp/b       # refuses if a private dictation appears anywhere
cat $O/mix/*_clips.jsonl >/tmp/b/clips.jsonl            # the first build's clip list
python3 -c 'import json,glob; d={}; [d.update(json.load(open(f))) for f in glob.glob("'$O'/mix/*_sources.json")]; json.dump(d,open("/tmp/b/sources.json","w"))'
tar czf /tmp/b/inputs.tgz -C /tmp/b clips.jsonl sources.json -C $O rewrites
colab new -s $S --gpu L4
colab upload -s $S /tmp/b/bundle.tgz /content/bundle.tgz
colab upload -s $S /tmp/b/inputs.tgz /content/inputs.tgz
colab ssh -s $S -- 'cd /content && mkdir -p logs inputs && tar xzf bundle.tgz && tar xzf inputs.tgz -C inputs \
  && (setsid nohup bash training/run_proof.sh >logs/run_proof.log 2>&1 </dev/null &)' </dev/null
colab ssh -s $S -- cat /content/logs/proof.status </dev/null   # poll every 5 to 10 min; also keeps the VM in contact
```

Download at the end (approved: the two models only, plus small text):

| File | Size |
| --- | --- |
| `/content/out/armU-BF16.gguf` | about 4.1 GB (the stock 1.7B converts to 4,083,088,032 bytes) |
| `/content/out/armR-BF16.gguf` | about 1.6 GB (stock Qwen3.5-0.8B: 1,557,660,704 bytes) |
| `/content/out/SHA256SUMS`, `/content/dev.tgz`, `/content/logs/*.json`, `build_stats.json`, `import_counts.json` | small |

Then `colab stop -s $S`. Neither `colab` nor the VM offers a safe way for the VM to release
itself, so a client must stop it; an L4 with no client contact was reclaimed after 21 to 35
minutes in E2b, which bounds the cost if the client dies but loses `/content`.

What E5a (2026-12-08) found that the chain already handles:

- vLLM's flashinfer JIT needs `ninja` on PATH (the Qwen teacher was dropped before it served).
- `prepare_corpora.py` hung at exit after streaming (datasets' threads): it now exits with
  `os._exit`. Tiny dry runs need `PREP_CAP_FLOOR_S=60`, or the per-session caps are shorter
  than one clip and the whole corpus is read.
- MUSAN: the us mirror's certificate does not match; elda is the fast mirror (8 MB/s, against
  2 MB/s at www). The stream stops once `noise/` has passed.
- Qwen3.5-0.8B is an image-text checkpoint; `AutoModelForCausalLM` in transformers 5.27 loads
  its 752M-parameter language model alone. It needs its own venv (`setup_r.sh`). Its first
  training steps take about 3 minutes while Triton autotunes the linear-attention kernels.
- Arm U, 20 steps on real clips: 0.40 s per step at batch 2, peak 15.7 GB. Arm R, 50 steps at
  batch 4: peak 14 GB.

### Continuing on the E5a session (`handy-teacher`, 2026-12-08)

State at hand-over (23:29 PST): `run_proof.sh` is running detached on `handy-teacher` (started by
`/content/go.sh`, PIDs 19525 go.sh, 19529 run_proof.sh; the stage running then was `recognise`,
PID 20644). Stages done: merge, import (23,545 kept, 0 rejected, 178 absent), terms, augment,
build_U. Setup, prep and check_clips were marked done by hand (`e5a` in the marker), since the
parts were built in this session. It chains on its own through recognise, build_UR, train_U,
train_R, dev_asr, dev_rewrite, dev_tar, gguf_U, gguf_R, sums, then writes `/content/proof/DONE`.
Nothing in it needs a person; the download and `colab stop` do.

On the VM:

- `/content/data/parts/<part>/`: the six parts (clips in `wav/`, `manifest.jsonl`, `clips.jsonl`,
  `data_stats.json`, `sources.json`). `/content/data/mix/`: merged `manifest.jsonl`,
  `teacher_in.jsonl`, `rewrites.jsonl`, `terms.jsonl`, `aug.jsonl` and `wav_aug/`,
  `train_U.jsonl`/`dev_U.jsonl`, `build_stats.json`; `recognised.jsonl` grows during recognise.
  `musan_noise` links to the nospeech part's copy.
- `/content/inputs/rewrites/{ami,ascend,earnings22}.jsonl`: the Mac's rewrites.
- `/content/models/`: Qwen3-ASR-1.7B, Qwen3-0.6B, Qwen3.5-0.8B. `/content/venv-r` (rewriter),
  `/content/transcribe.cpp` at fcdf11c, `/content/llama.cpp`.
- Outputs to come: `/content/out_U/checkpoint-*` (arm U; 500-step saves, last 2 kept, plus the
  final step), `/content/out_R` (arm R), `/content/dev/` and `/content/dev.tgz`,
  `/content/out/armU-BF16.gguf`, `/content/out/armR-BF16.gguf`, `/content/out/SHA256SUMS`.
- Logs: `/content/logs/proof.status` (one line per stage start, ok or FAIL),
  `/content/logs/proof_<stage>.log`, `/content/logs/train_U.json` (arm U metrics at the end).
- Leftovers from the E5a checks, safe to delete: `/content/data/dry`, `/content/out_check_*`,
  `/content/dev_check`, `/content/conv_*.gguf`.

Poll (one cheap command; it also keeps the VM in contact; every 5 to 10 minutes):

```bash
colab ssh -s handy-teacher -- 'tail -3 /content/logs/proof.status; pgrep -f run_proof.sh >/dev/null && echo alive || echo DEAD; \
  grep -E "^[0-9]+/[0-9]+" /content/logs/proof_recognise.log | tail -1; \
  grep -o "{.loss.: [0-9.]*" /content/logs/proof_train_U.log | tail -2; ls /content/out_U 2>/dev/null; \
  grep "^step" /content/logs/proof_train_R.log 2>/dev/null | tail -1; \
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader' </dev/null
```

Healthy: `alive`, the last stage line says `start` and its counter moves between polls
(recognise prints done/total, about 8 clips/s; arm U logs a loss every 10 steps; arm R prints
`step n/N`), GPU busy. Dead: `DEAD` with no `DONE` line, or a `FAIL` line. Note `colab ssh
--force` kills every other ssh session to the VM, so do not run two pollers.

Restart after a death: read the failed stage's log, fix, then run the chain again; finished
stages are skipped by their markers. Do not overwrite `/content/training/run_proof.sh` while the
chain is still running (bash reads the script as it goes). recognise resumes by itself (ids
already in `recognised.jsonl` are skipped). arm U: add `--resume 1` to the `train_U` line to
continue from the newest `/content/out_U/checkpoint-*` (the stock script's own flag); without it
the epoch starts over. arm R (about 15 to 30 minutes) starts over. Restart command:

```bash
colab ssh -s handy-teacher -- 'cd /content && (setsid nohup bash training/run_proof.sh >>logs/run_proof.log 2>&1 </dev/null &)' </dev/null
```

Collect (approved: the two GGUF files, into `training/out/`, plus small text). Check `df -g /`
first; the E5a conversions came to 3.9 GB (fine-tuned arm U) and 1.6 GB (rewriter).

```bash
O=$REPO/training/out
for f in armU-BF16.gguf armR-BF16.gguf SHA256SUMS; do colab download -s handy-teacher /content/out/$f $O/$f; done
colab download -s handy-teacher /content/dev.tgz $O/dev.tgz
(cd $O && shasum -a 256 -c SHA256SUMS)
colab stop -s handy-teacher; colab sessions; colab usage     # none, 0.00/hr
```
