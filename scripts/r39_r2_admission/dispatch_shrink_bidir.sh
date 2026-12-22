#!/usr/bin/env bash
set -euo pipefail
W=$1
PANEL=$2
RUN=$3
PY=${R39_PYTHON:-$HOME/venvs/mt-r39-dense-r1/bin/python}
LEASE=${V100_LEASE:-/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh}
exec >> "$RUN/driver.log" 2>&1
finish() { rc=$?; printf '%s\n' "$rc" > "$RUN/exit.code"; echo "$(date -u +%FT%TZ) exit=$rc"; }
trap finish EXIT
cd "$W"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$LEASE" run --holder mt-r39r2-bidir-half-v1 --project mt-pruning-platform --batch r39-r2-bidir-half-v1 \
  --kind gpu --max-minutes 120 --unit mt-r39r2-bidir-half-lease-v1 -- \
  /bin/bash "$W/scripts/r39_r2_admission/run_shrink_bidir.sh" "$W" "$PANEL" "$RUN"
PYTHONDONTWRITEBYTECODE=1 nice -n 10 "$PY" -B scripts/r39_r2_admission/shrink_report.py --directory "$RUN"
BASE="$HOME/.cache/mt-pruning/r39-r1-p01-hf18-fp16-vv1/records.json"
CAND="$RUN/historical-half/records.json"
PYTHONDONTWRITEBYTECODE=1 nice -n 10 "$PY" -I -B scripts/r39_specialization/f01_sft/f01_gate.py \
  --base "$BASE" --candidate "$CAND" --out "$RUN/historical-gate.json"
if "$PY" - "$RUN/historical-gate.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))["mechanical"]
sys.exit(0 if all(m.values()) else 1)
PY
then
  "$PY" -I -B scripts/r39_specialization/f01_sft/f01_read.py sheet --base "$BASE" --candidate "$CAND" --blind > "$RUN/historical-half.blind.txt"
fi
