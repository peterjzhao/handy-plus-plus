#!/usr/bin/env bash
# E5a trainer checks on the tiny dry-run mix ($R, from dryrun_data.sh). Targets are PLACEHOLDERS
# (the verbatim text), only to prove the files are accepted and a few steps train.
# Status lines in /content/logs/checks.status; one log per step in /content/logs/check_<step>.log.
set -uo pipefail
R=${R:-/content/data/dry}; L=/content/logs; D=/content/training/data
cd /content
: >$L/checks.status
step() {  # name cmd...
  local name=$1; shift
  local t=$(date +%s)
  if "$@" >$L/check_$name.log 2>&1; then echo "$name ok $(( $(date +%s) - t ))s" >>$L/checks.status
  else echo "$name FAIL $(( $(date +%s) - t ))s" >>$L/checks.status; return 1; fi
}
# placeholder rewrites: the verbatim text, through the same import path real rewrites take
python3 -c "
import json
with open('$R/placeholder_rw.jsonl','w') as f:
    for l in open('$R/teacher_in.jsonl'):
        r = json.loads(l); f.write(json.dumps({'id': r['id'], 'rewrite': r['verbatim']}, ensure_ascii=False) + '\n')"
step import python3 $D/import_rewrites.py --in $R/teacher_in.jsonl --rewrites $R/placeholder_rw.jsonl \
  --out $R/rewrites.jsonl --source placeholder
step terms python3 $D/make_terms.py --manifest $R/manifest.jsonl --rewrites $R/rewrites.jsonl --out $R/terms.jsonl
step augment python3 $D/augment.py --root $R
step build_U python3 $D/build_jsonl.py build --root $R --arms U
step smoke_U env SMOKE_FIX_LABELS=1 python3 training/smoke_sft.py --metrics_out $L/check_smoke_U.json \
  --freeze_audio 1 --model_path /content/models/Qwen3-ASR-1.7B --train_file $R/train_U.jsonl \
  --output_dir /content/out_check_U --batch_size 2 --grad_acc 1 --max_steps 20 --save_strategy no
step recognise python3 $D/build_jsonl.py recognise --root $R --model /content/models/Qwen3-ASR-1.7B --batch 16
step build_UR python3 $D/build_jsonl.py build --root $R --arms U R
step rewriter_R /content/venv-r/bin/python training/train_rewriter.py --model /content/models/Qwen3.5-0.8B \
  --train $R/train_R.jsonl --dev $R/dev_R.jsonl --out /content/out_check_R --max_steps 50 \
  --batch_size 4 --grad_acc 1 --log_every 5 \
  || step rewriter_R_fallback python3 training/train_rewriter.py --model /content/models/Qwen3-0.6B \
  --train $R/train_R.jsonl --dev $R/dev_R.jsonl --out /content/out_check_R06 --max_steps 50 \
  --batch_size 4 --grad_acc 1 --log_every 5
echo "all done" >>$L/checks.status
