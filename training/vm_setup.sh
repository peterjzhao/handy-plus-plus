#!/usr/bin/env bash
# One-time setup on a fresh Colab VM. Run from /content/training.
# Prints machine facts, installs qwen-asr, fetches the model and builds data.
set -euo pipefail
mkdir -p /content/logs /content/models

echo "== machine"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "cpus $(nproc)"
free -g | head -2
df -h /content | tail -1
python -c 'import sys, torch; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda)'

echo "== model download (background)"
( t=$(date +%s); python -c 'from huggingface_hub import snapshot_download as s; s("Qwen/Qwen3-ASR-1.7B", local_dir="/content/models/Qwen3-ASR-1.7B")' >/content/logs/model_dl.log 2>&1 \
  && echo "model_dl_s $(( $(date +%s) - t ))" >>/content/logs/model_dl.log ) &
MPID=$!

echo "== data (background)"
( t=$(date +%s); python /content/training/make_smoke_data.py >/content/logs/data.log 2>&1 \
  && echo "data_s $(( $(date +%s) - t ))" >>/content/logs/data.log ) &
DPID=$!

echo "== pip"
t=$(date +%s)
uv pip install --system qwen-asr==0.0.6 datasets >/content/logs/pip.log 2>&1 || pip install qwen-asr==0.0.6 datasets >>/content/logs/pip.log 2>&1
echo "pip_s $(( $(date +%s) - t ))"
python -c 'import torch, transformers, accelerate; print("after pip: torch", torch.__version__, "transformers", transformers.__version__, "accelerate", accelerate.__version__)'

wait $MPID; tail -2 /content/logs/model_dl.log
wait $DPID; tail -2 /content/logs/data.log
du -sh /content/models/Qwen3-ASR-1.7B
