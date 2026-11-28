#!/usr/bin/env bash
# R25 A3.1 persistent runner; Python owns pipeline.lock then batch.lock.
set -uo pipefail
R="$HOME/.cache/mt-pruning"
RUN="$R/r25-a3-round1-primary-v1"
SOURCE="$HOME/mt-pruning-r25-a3/docs/research/r25-a3-round1-primary.py"
MODE="${1:---execute}"
if [[ "$MODE" != "--execute" && "$MODE" != "--resume" ]]; then
  printf 'usage: %s [--execute|--resume]\n' "$0" >&2
  exit 64
fi
export PYTHONPATH="/home/cc/mt-pruning-platform"
export CUDA_VISIBLE_DEVICES=""
cd /home/cc
/home/cc/miniconda3/envs/mt-pruning/bin/python "$SOURCE" "$MODE" --root "$RUN" >> "$R/r25-a3-round1-primary-v1.log" 2>> "$R/r25-a3-round1-primary-v1.stderr"
rc=$?
tmp="$R/.r25-a3-round1-process-exit.$$"
printf '%s\n' "$rc" > "$tmp"
sync "$tmp"
mv "$tmp" "$R/r25-a3-round1-primary-v1.process.exit"
exit "$rc"
