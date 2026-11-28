#!/usr/bin/env bash
# R25 G1 batch 1 persistent runner; Python owns both exclusive locks.
set -uo pipefail
R="$HOME/.cache/mt-pruning"
RUN="$R/r25-g1-operator-variants-v1"
SOURCE="$HOME/mt-pruning-r25-g1/docs/research/r25-g1-operator-variants.py"
export PYTHONPATH="/home/cc/mt-pruning-platform"
export CUDA_VISIBLE_DEVICES="0"
cd /home/cc
/home/cc/miniconda3/envs/voxcpm/bin/python "$SOURCE" --execute --root "$RUN" >> "$R/r25-g1-operator-variants-v1.log" 2>> "$R/r25-g1-operator-variants-v1.stderr"
rc=$?
tmp="$R/.r25-g1-process-exit.$$"
printf '%s\n' "$rc" > "$tmp"
sync "$tmp"
mv "$tmp" "$R/r25-g1-operator-variants-v1.process.exit"
exit "$rc"
