#!/usr/bin/env bash
# R39-R1: one bounded GPU command of this batch under the #27 shared lease.
#
#   leased.sh BATCH MINUTES -- command [args...]
#
# Run it as a transient user unit whose name does not match ^r[0-9]+- (the lease reads such a
# name as a running wave):  systemd-run --user --unit mt-r39r1-<name> --collect bash leased.sh ...
# The lease answers busy with exit 75: the queue then waits a minute and asks again (at most 120
# times). Anything else stops the queue and is returned.
set -u
BATCH="$1"; MINUTES="$2"; shift 2
[ "${1:-}" = "--" ] && shift
L=/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh
UNIT="mt-r39r1-lease-$(printf '%s' "$BATCH" | tr -c 'A-Za-z0-9' '-')"
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
attempt=0
while :; do
  "$L" run --holder zcode:builder-i152 --project mt-pruning-platform --batch "$BATCH" --kind gpu \
    --max-minutes "$MINUTES" --unit "$UNIT" -- "$@"
  rc=$?
  if [ "$rc" -eq 0 ]; then log "$BATCH terminal"; exit 0; fi
  if [ "$rc" -eq 75 ] && [ "$attempt" -lt 120 ]; then attempt=$((attempt + 1)); log "lease busy ($attempt)"; sleep 60; continue; fi
  log "$BATCH: rc=$rc; the queue stops"
  exit "$rc"
done
