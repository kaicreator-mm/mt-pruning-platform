#!/usr/bin/env bash
# Run inside the shared GPU lease. All inputs are bound by registration.json.
set -euo pipefail
W=$1
PANEL=$2
RUN=$3
PY=${R39_PYTHON:-$HOME/venvs/mt-r39-dense-r1/bin/python}
cd "$W"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for ARM in base seed1 bidir; do
  echo "$(date -u +%FT%TZ) starting $ARM"
  "$PY" -I -B scripts/r39_r2_admission/fresh_dev_eval.py --panel "$PANEL" --directory "$RUN" --arm "$ARM"
  test -s "$RUN/$ARM/receipt.json"
done
