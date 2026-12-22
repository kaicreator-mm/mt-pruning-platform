#!/usr/bin/env bash
# A single shared lease covers all three generation arms. Analysis is CPU-only.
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
"$LEASE" run --holder mt-r39r2-fresh-dev-v1 --project mt-pruning-platform --batch r39-r2-v2-fresh-dev-v1 \
  --kind gpu --max-minutes 120 --unit mt-r39r2-fresh-dev-lease-v1 -- \
  /bin/bash "$W/scripts/r39_r2_admission/run_fresh_dev.sh" "$W" "$PANEL" "$RUN"
PYTHONDONTWRITEBYTECODE=1 nice -n 10 "$PY" -B scripts/r39_r2_admission/paired_audit.py \
  --base "$RUN/base/records.json" --candidate "seed1=$RUN/seed1/records.json" \
  --candidate "bidir=$RUN/bidir/records.json" --out "$RUN/paired-audit.json"
