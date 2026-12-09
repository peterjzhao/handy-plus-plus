#!/bin/bash
# arm R rewriter env: its own venv with a current transformers
set -euo pipefail
L=/content/logs
unset HF_TOKEN || true
uv venv -q --system-site-packages /content/venv-r 2>/dev/null || uv venv -q /content/venv-r
VIRTUAL_ENV=/content/venv-r uv pip install -U "transformers>=5" accelerate
/content/venv-r/bin/python -c "import transformers, torch; print('venv-r transformers', transformers.__version__, 'torch', torch.__version__)"
python3 -c 'from huggingface_hub import snapshot_download as s; s("Qwen/Qwen3.5-0.8B", local_dir="/content/models/Qwen3.5-0.8B")'
python3 -c 'import json; c=json.load(open("/content/models/Qwen3.5-0.8B/config.json")); print(c.get("architectures"), c.get("model_type"), list(c.keys())[:30])'
touch $L/setup_r.done
