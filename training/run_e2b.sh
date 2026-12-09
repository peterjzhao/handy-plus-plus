#!/usr/bin/env bash
# E2b on the L4: two timed runs back to back, detached, label fix on.
#   e2b_frozen: audio encoder frozen, batch 4, 30 s warm-up + 8 min measured
#   e2b_full:   everything trainable, batch 2, 30 s warm-up + 4 min measured
# Start with:  setsid nohup bash run_e2b.sh >/content/logs/e2b.log 2>&1 </dev/null &
set -uo pipefail
M=/content/models/Qwen3-ASR-1.7B
D=/content/data/train.jsonl
cd /content/training
export SMOKE_FIX_LABELS=1
date -u +"e2b start %H:%M:%S"
python smoke_sft.py --metrics_out /content/logs/e2b_frozen.json --freeze_audio 1 \
  --warmup_seconds 30 --max_seconds 510 --max_steps 100000 \
  --model_path $M --train_file $D --output_dir /content/out_e2b_frozen \
  --batch_size 4 --grad_acc 1 --log_steps 1 --save_strategy no >/content/logs/e2b_frozen.log 2>&1
date -u +"frozen done %H:%M:%S exit $?"
python smoke_sft.py --metrics_out /content/logs/e2b_full.json \
  --warmup_seconds 30 --max_seconds 270 --max_steps 100000 \
  --model_path $M --train_file $D --output_dir /content/out_e2b_full \
  --batch_size 2 --grad_acc 1 --log_steps 1 --save_strategy no >/content/logs/e2b_full.log 2>&1
date -u +"full done %H:%M:%S exit $?"
