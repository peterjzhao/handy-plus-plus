#!/usr/bin/env bash
# E5a: each corpus at a few minutes of audio, one part at a time so one failure does not hide
# the others. CPU and network only. Log per part: /content/logs/prep_<part>.log, status lines in
# /content/logs/prep.status ("<part> ok|fail <seconds>").
set -uo pipefail
R=${R:-/content/data/dry}
export PREP_CAP_FLOOR_S=${PREP_CAP_FLOOR_S:-60}
L=/content/logs; mkdir -p $L $R
cd /content
: >$L/prep.status
uv pip install --system -q datasets soundfile >$L/prep_pip.log 2>&1 || pip install -q datasets soundfile >>$L/prep_pip.log 2>&1
part() {
  local name=$1; shift
  local t=$(date +%s)
  if python3 training/data/prepare_corpora.py --root $R --only "$name" "$@" >$L/prep_$name.log 2>&1; then
    echo "$name ok $(( $(date +%s) - t ))" >>$L/prep.status
  else
    echo "$name fail $(( $(date +%s) - t ))" >>$L/prep.status
  fi
}
part ami --ami-hours 0.05
part earnings22 --earnings-hours 0.05 --earnings-clean-hours 0.02
part libritts_r --libritts-hours 0.03
part ascend --ascend-hours 0.05
part ears --ears-hours 0.03
part nospeech --nospeech-hours 0.02 --musan-max-files 5
echo "all done" >>$L/prep.status
