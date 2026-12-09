#!/usr/bin/env bash
# Training packages and base models on the VM (system Python; the teacher has its own venv).
# Marker: /content/logs/setup_train.done. Log: /content/logs/setup_train.log
set -euo pipefail
L=/content/logs; M=/content/models
mkdir -p $L $M
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
uv pip install --system qwen-asr==0.0.6 datasets soundfile gguf \
  || pip install qwen-asr==0.0.6 datasets soundfile gguf
python3 -c '
from huggingface_hub import snapshot_download as s
s("Qwen/Qwen3-ASR-1.7B", local_dir="/content/models/Qwen3-ASR-1.7B")
s("Qwen/Qwen3-0.6B", local_dir="/content/models/Qwen3-0.6B")'
python3 -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)'
touch $L/setup_train.done
