#!/usr/bin/env bash
set -euo pipefail
# This command requires actual reviewed data, independently admitted plan and
# synthetic-memory receipt. It cannot create its own admission.
[[ $# == 5 ]] || { echo 'usage: run_segment.sh PLAN PLAN_SHA ADMISSION ADMISSION_SHA STOP_AT'; exit 64; }
PLAN=$1; PH=$2; AD=$3; AH=$4; STOP=$5
R=$HOME/.cache/mt-pruning; HERE=$(cd "$(dirname "$0")" && pwd)
PY=$R/r29-k64-qlora-feas-v1/venv/bin/python
export PYTHONNOUSERSITE=1; unset PYTHONPATH
"$PY" -B "$HERE/train_scale.py" --root "$R" --plan "$PLAN" --plan-sha "$PH" --admission "$AD" --admission-sha "$AH" --preflight
RUN=$("$PY" -I -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["run"])' "$PLAN")
bash "$R/r30-k64-distill-v2/lease-step.sh" "$RUN" gpu 170 --hold-akg-lock -- "$PY" -B "$HERE/train_scale.py" --root "$R" --plan "$PLAN" --plan-sha "$PH" --admission "$AD" --admission-sha "$AH" --stop-at "$STOP"
