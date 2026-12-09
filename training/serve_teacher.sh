#!/usr/bin/env bash
# Start the teacher server on the VM, detached. Usage: serve_teacher.sh vllm|llamacpp
#   vllm:     cpatonn/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit on vLLM, port 8000 (primary)
#   llamacpp: unsloth/Qwen3.8-27B-GGUF Q4_K_M on llama.cpp (CUDA build), port 8080 (fallback)
# Ready when /content/logs/teacher.ready exists (it holds the base URL).
# Logs: /content/logs/teacher_{dl,pip,serve}.log. Downloads are anonymous (no token).
set -euo pipefail
KIND=${1:-vllm}
L=/content/logs; M=/content/models
mkdir -p $L $M
rm -f $L/teacher.ready
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

wait_ready() {  # $1 = base URL
  for _ in $(seq 1 360); do
    if ! pgrep -f "vllm serve|llama-server" >/dev/null; then echo "teacher server died" >>$L/teacher_serve.log; return 1; fi
    if curl -sf "$1/models" >/dev/null 2>&1; then echo "$1" >$L/teacher.ready; echo "teacher ready $1 $(date +%T)" >>$L/teacher_serve.log; return 0; fi
    sleep 5
  done
  echo "teacher not ready after 30 min" >>$L/teacher_serve.log; return 1
}

if [ "$KIND" = vllm ]; then
  REPO=cpatonn/Qwen3-30B-A3B-Instruct-2507-AWQ-4bit
  ( python3 -c "from huggingface_hub import snapshot_download as s; s('$REPO', local_dir='$M/teacher-awq')" \
      >$L/teacher_dl.log 2>&1 && echo "dl done $(date +%T)" >>$L/teacher_dl.log ) &
  DL=$!
  if [ ! -x /content/venv-vllm/bin/vllm ]; then
    ( uv venv -q /content/venv-vllm && VIRTUAL_ENV=/content/venv-vllm uv pip install vllm ) >$L/teacher_pip.log 2>&1
  fi
  # vLLM JIT-compiles kernels (flashinfer) with ninja, found on PATH
  [ -x /content/venv-vllm/bin/ninja ] || VIRTUAL_ENV=/content/venv-vllm uv pip install ninja >>$L/teacher_pip.log 2>&1
  export PATH=/content/venv-vllm/bin:$PATH
  echo "pip done $(date +%T)" >>$L/teacher_pip.log
  wait $DL
  /content/venv-vllm/bin/vllm serve $M/teacher-awq --served-model-name teacher \
    --max-model-len 4096 --max-num-seqs 32 --gpu-memory-utilization 0.92 \
    --enable-prefix-caching --kv-cache-dtype "${KV_DTYPE:-fp8}" >$L/teacher_serve.log 2>&1 &
  wait_ready http://127.0.0.1:8000/v1
else
  F=Qwen3.8-27B-UD-Q4_K_M.gguf
  ( python3 -c "from huggingface_hub import hf_hub_download as h; h('unsloth/Qwen3.8-27B-GGUF', '$F', local_dir='$M')" \
      >$L/teacher_dl.log 2>&1 && echo "dl done $(date +%T)" >>$L/teacher_dl.log ) &
  DL=$!
  if [ ! -x /content/llama.cpp/build/bin/llama-server ]; then
    ( cd /content && { [ -d llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp; } \
      && cd llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
      && cmake --build build -j "$(nproc)" --target llama-server ) >$L/teacher_pip.log 2>&1
  fi
  wait $DL
  /content/llama.cpp/build/bin/llama-server -m $M/$F -ngl 99 -c 16384 -np 8 --jinja --port 8080 \
    >$L/teacher_serve.log 2>&1 &
  wait_ready http://127.0.0.1:8080/v1
fi
