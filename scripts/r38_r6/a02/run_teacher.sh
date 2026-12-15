#!/usr/bin/env bash
# R38-R6 A02 teacher panel: wait for the R38-R5 queue, then run the one no-replay controller.
#
# The lease is requested only after the predecessor receipt has ended, and the controller is
# retried only while the GPU or the shared locks are busy (no claim is written in that case).
#
# Usage: run_teacher.sh SOURCE_DIR SOURCE_COMMIT WAIT_FOR_RECEIPT_OR_EMPTY
set -u
SRC="$1"; COMMIT="$2"; WAIT="${3:-}"
PY=/usr/bin/python3
ROOT=/home/cc/.cache/mt-pruning
STDERR="$ROOT/.r38-r6-a02-teacher.stderr"

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

# The shared lease counts every active unit named rNN-... as running MT work and refuses
# new batches while one is active: a queue or waiter must never run under such a name.
unit=$(sed -E 's#.*/([^/]+)\.service$#\1#' /proc/self/cgroup | tail -1)
if [[ "$unit" =~ ^r[0-9]+- ]]; then
  log "unit '$unit' matches the lease's MT pattern; run this under another unit name"
  exit 2
fi

if [ -n "$WAIT" ]; then
  log "waiting for $WAIT"
  while ! grep -qE 'CHAIN_TERMINAL|CHAIN_FAILED_NO_REPLAY' "$WAIT" 2>/dev/null; do sleep 30; done
  sleep 20  # let the lease release settle
fi

attempt=0
while :; do
  log "start teacher panel"
  "$PY" -I -B "$SRC/scripts/r38_r6/a02/teacher_panel.py" controller --source-commit "$COMMIT" \
      --max-minutes 120 --timeout-s 6600 2>"$STDERR"
  rc=$?
  if [ "$rc" -eq 0 ]; then
    log "end teacher panel"
    exit 0
  fi
  if grep -q "busy" "$STDERR" && [ "$attempt" -lt 240 ]; then
    attempt=$((attempt + 1))
    log "deferred: GPU or shared locks busy (retry $attempt)"
    sleep 60
    continue
  fi
  log "end teacher panel rc=$rc; no retry"
  cat "$STDERR" >&2
  exit "$rc"
done
