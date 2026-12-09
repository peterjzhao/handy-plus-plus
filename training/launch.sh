#!/usr/bin/env bash
# Start a run detached from the calling shell, so it survives the local
# `colab ssh` / `colab exec` exiting.  Usage: launch.sh NAME [smoke_sft args...]
# Log: /content/logs/NAME.log   Metrics: /content/logs/NAME.json   PID: /content/logs/NAME.pid
set -euo pipefail
NAME=$1; shift
mkdir -p /content/logs
cd /content/training
setsid nohup python smoke_sft.py --metrics_out "/content/logs/$NAME.json" "$@" \
  >"/content/logs/$NAME.log" 2>&1 </dev/null &
echo $! >"/content/logs/$NAME.pid"
echo "started $NAME pid $(cat /content/logs/$NAME.pid)"
