#!/usr/bin/env bash
# The 50 h mix at full size: every part in its own root, in parallel (CPU and network), then one
# merged manifest in $R. Markers: /content/proof/prep_<part>.done and prep_merge.done; logs:
# /content/logs/full_<part>.log. A part whose marker exists is skipped on rerun.
# Each part's transcripts that need a rewrite are in $P/<part>/teacher_in.jsonl as soon as its
# marker appears.
set -uo pipefail
R=${R:-/content/data/mix}; P=${P:-/content/data/parts}; K=/content/proof; L=/content/logs
mkdir -p $R $P $K $L
cd /content
unset PREP_CAP_FLOOR_S
part() {
  local name=$1; shift
  [ -f $K/prep_$name.done ] && return 0
  local t=$(date +%s)
  rm -rf $P/$name
  if python3 training/data/prepare_corpora.py --root $P/$name --only $name "$@" >$L/full_$name.log 2>&1; then
    echo "$name $(( $(date +%s) - t ))s" >$K/prep_$name.done
    echo "$(date +%T) prep $name ok" >>$L/proof.status
  else
    echo "$(date +%T) prep $name FAIL" >>$L/proof.status
  fi
}
for p in ami earnings22 libritts_r ascend ears nospeech; do part $p & done
wait
for p in ami earnings22 libritts_r ascend ears nospeech; do
  [ -f $K/prep_$p.done ] || { echo "$(date +%T) merge skipped: $p missing" >>$L/proof.status; exit 1; }
done
python3 training/data/prepare_corpora.py --root $R \
  --merge $P/ami $P/earnings22 $P/libritts_r $P/ascend $P/ears $P/nospeech >$L/full_merge.log 2>&1 \
  && touch $K/prep_merge.done && echo "$(date +%T) prep merge ok" >>$L/proof.status
