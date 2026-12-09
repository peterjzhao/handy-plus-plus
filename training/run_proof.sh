#!/usr/bin/env bash
# E5, the proof run, as one detached chain on a fresh Colab L4. Never interactive.
#
# Before starting, upload to /content: bundle.tgz (make_bundle.py) and an inputs folder:
#   /content/inputs/clips.jsonl     the clip list of the first build (to check the rebuild against)
#   /content/inputs/sources.json    dataset commits of the first build (pins the rebuild)
#   /content/inputs/rewrites/*.jsonl   {id, rewrite} written on the Mac
# Start:  cd /content && tar xzf bundle.tgz && (setsid nohup bash training/run_proof.sh \
#           >logs/run_proof.log 2>&1 </dev/null &)
# Poll:   cat /content/logs/proof.status        (one line per finished or failed stage)
# A stage writes /content/proof/<stage>.done when it succeeds and is skipped on a rerun; a failed
# stage writes "<stage> FAIL" and the chain stops there. /content/proof/DONE ends a full run.
set -uo pipefail
R=/content/data/mix; P=/content/data/parts; K=/content/proof; L=/content/logs; I=/content/inputs
T=/content/training; D=$T/data; M=/content/models
mkdir -p $R $K $L
cd /content
export SMOKE_FIX_LABELS=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
note() { echo "$(date +%T) $*" | tee -a $L/proof.status; }
stage() {  # stage NAME CMD... : skip if done, else run with its own log, stop the chain on failure
  local name=$1; shift
  [ -f $K/$name.done ] && return 0
  local t=$(date +%s)
  note "$name start"
  if "$@" >$L/proof_$name.log 2>&1; then
    echo "$(( $(date +%s) - t ))s" >$K/$name.done; note "$name ok $(( $(date +%s) - t ))s"
  else
    note "$name FAIL (see $L/proof_$name.log)"; exit 1
  fi
}
latest_ckpt() { ls -d "$1"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1; }

# 1. packages and base models (system Python for the speech side, venv-r for the rewriter)
stage setup_train bash $T/setup_train.sh
stage setup_r bash $T/setup_r.sh

# 2. the mix, rebuilt at the first build's dataset commits, checked clip by clip
stage prep env PREP_REVISIONS=$I/sources.json bash $T/full_prep.sh
stage prep_ok test -f $K/prep_merge.done
stage check_clips python3 $D/prepare_corpora.py --root $R --check-clips $I/clips.jsonl
# augment.py reads ROOT/musan_noise; the nospeech part fetched it into its own root
stage musan_link ln -sfn $P/nospeech/musan_noise $R/musan_noise

# 3. the rewrites written on the Mac, through the teacher's checks (rejects dropped and counted)
stage import bash -c "python3 $D/import_rewrites.py --in $R/teacher_in.jsonl --rewrites $I/rewrites/*.jsonl \
  --out $R/rewrites.jsonl --source mac | tee $L/import_counts.json"

# 4. terms, noise, files for arm U
stage terms python3 $D/make_terms.py --manifest $R/manifest.jsonl --rewrites $R/rewrites.jsonl --out $R/terms.jsonl
stage augment python3 $D/augment.py --root $R
stage build_U python3 $D/build_jsonl.py build --root $R --arms U

# 5. the stock recogniser over the same audio and terms (arm R input), then both arms' files
stage recognise python3 $D/build_jsonl.py recognise --root $R --model $M/Qwen3-ASR-1.7B --batch 32
stage build_UR python3 $D/build_jsonl.py build --root $R --arms U R
# 6. arm U: Qwen3-ASR 1.7B, decoder only, batch 2, label fix, one epoch, clips up to 28 s
stage train_U python3 $T/smoke_sft.py --metrics_out $L/train_U.json --freeze_audio 1 \
  --model_path $M/Qwen3-ASR-1.7B --train_file $R/train_U.jsonl --output_dir /content/out_U \
  --batch_size 2 --grad_acc 8 --epochs 1 --save_strategy steps --save_steps 500 --save_total_limit 2 --save_final 1

# 7. arm R: the rewriter
stage train_R /content/venv-r/bin/python $T/train_rewriter.py --model $M/Qwen3.5-0.8B \
  --train $R/train_R.jsonl --dev $R/dev_R.jsonl --out /content/out_R --epochs 1 --batch_size 4 --grad_acc 8

# 8. dev outputs of the three systems (300 clips) for eval/score.py
U=$(latest_ckpt /content/out_U)
stage dev_asr python3 $T/dev_eval.py asr --root $R --out /content/dev --u_model "$U"
stage dev_rewrite /content/venv-r/bin/python $T/dev_eval.py rewrite --root $R --out /content/dev --r_model /content/out_R
stage dev_tar tar czf /content/dev.tgz -C /content dev

# 9. GGUF: arm U with transcribe.cpp's converter, arm R with llama.cpp's
stage gguf_U bash -c "{ [ -d transcribe.cpp ] || git clone -q https://github.com/handy-computer/transcribe.cpp; } \
  && cd transcribe.cpp && git fetch -q --depth 1 origin fcdf11c; git checkout -q fcdf11c \
  && python3 scripts/convert-qwen3_asr.py $U /content/out/armU-BF16.gguf --repo-id Qwen/Qwen3-ASR-1.7B"
stage gguf_R bash -c "{ [ -d llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp; } \
  && VIRTUAL_ENV=/content/venv-r uv pip install -q -e llama.cpp/gguf-py sentencepiece \
  && /content/venv-r/bin/python llama.cpp/convert_hf_to_gguf.py /content/out_R --outtype bf16 \
     --outfile /content/out/armR-BF16.gguf"
stage sums bash -c "cd /content/out && sha256sum *.gguf >SHA256SUMS && ls -l >sizes.txt"
touch $K/DONE
note "DONE"
