#!/usr/bin/env bash
# R39-R1 P01: one HF baseline arm on the V100 under the #27 shared lease.
#
#   run_leased.sh ARM VERSION [LIMIT]        ARM is hf18-fp16 or hf7-nf4; LIMIT makes a smoke run
#
# Run it as a transient user unit (its name must not match ^r[0-9]+-, which the lease reads as a
# running wave):  systemd-run --user --unit mt-r39r1-p01-<arm>-v<N> --collect bash run_leased.sh ARM N
# A finished batch is never repeated: the output directory is created once by the worker. The lease
# reports busy with exit 75; the queue then waits a minute and asks again, and stops on anything else.
set -u
ARM="$1"; VERSION="$2"; LIMIT="${3:-}"
W=/home/cc/worktrees/mt-r39-dense-r1
PY=/home/cc/venvs/mt-r39-dense-r1/bin/python
L=/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh
OUT="/home/cc/.cache/mt-pruning/r39-r1-p01-$ARM-v$VERSION"
case "$ARM" in
  hf18-fp16) MINUTES=60;;
  hf7-nf4) MINUTES=150;;
  *) echo "unknown arm $ARM" >&2; exit 2;;
esac
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
if [ -e "$OUT" ]; then log "$(basename "$OUT") exists; not repeated"; exit 0; fi
ARGS=(--arm "$ARM" --out "$OUT"); [ -n "$LIMIT" ] && ARGS+=(--limit "$LIMIT")

attempt=0
while :; do
  "$L" run --holder zcode:builder-i152 --project mt-pruning-platform --batch "r39-r1-p01-$ARM-v$VERSION" \
    --kind gpu --max-minutes "$MINUTES" --unit "mt-r39r1-lease-p01-$ARM-v$VERSION" -- \
    "$PY" -I -B "$W/scripts/r39_specialization/p01_baseline/hf_baseline.py" "${ARGS[@]}"
  rc=$?
  if [ "$rc" -eq 0 ]; then log "r39-r1-p01-$ARM-v$VERSION terminal"; exit 0; fi
  if [ "$rc" -eq 75 ] && [ "$attempt" -lt 120 ]; then attempt=$((attempt + 1)); log "lease busy ($attempt)"; sleep 60; continue; fi
  log "r39-r1-p01-$ARM-v$VERSION: rc=$rc; the queue stops"
  exit "$rc"
done
