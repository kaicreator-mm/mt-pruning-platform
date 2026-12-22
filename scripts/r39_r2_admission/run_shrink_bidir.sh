#!/usr/bin/env bash
set -euo pipefail
W=$1
PANEL=$2
RUN=$3
PY=${R39_PYTHON:-$HOME/venvs/mt-r39-dense-r1/bin/python}
cd "$W"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for STEP in fresh historical; do
  echo "$(date -u +%FT%TZ) starting $STEP"
  "$PY" -I -B scripts/r39_r2_admission/shrink_bidir.py --panel "$PANEL" --directory "$RUN" --step "$STEP"
done
