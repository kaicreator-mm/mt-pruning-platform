#!/usr/bin/env bash
# R38-R5 B01: continue the 128-step training chain if its lease ends it early, then run the
# evaluation queue on the continued chain. Does nothing when the chain ended normally and
# the first queue continues it.
#
# The worker authenticates the checkpoint itself (reload record, file hash, byte-identical
# training code, checkpoint identities); this script only picks the last step for which both
# the file and the reload record exist.
#
# Usage: [CONTINUED=batch] recover_and_queue.sh SOURCE_DIR SOURCE_COMMIT INTERRUPTED_CHAIN_RECEIPT --
#          "phase|minutes|timeout_s|extra arguments" ...
set -u
SRC="$1"; COMMIT="$2"; WAIT="$3"
shift 3
[ "${1:-}" = "--" ] || { echo "expected -- before jobs" >&2; exit 2; }
shift
PY=/usr/bin/python3
WORKER="$SRC/scripts/r38_r5/b01/b01_worker.py"
ROOT=/home/cc/.cache/mt-pruning
INTERRUPTED=r38-r5-b01-train-v6
# Each attempt at the continuation is its own no-replay batch.
CONTINUED="${CONTINUED:-r38-r5-b01-train-v7}"

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

# The shared lease counts every active unit named rNN-... as running MT work and refuses
# new batches while one is active: a queue or waiter must never run under such a name.
unit=$(sed -E 's#.*/([^/]+)\.service$#\1#' /proc/self/cgroup | tail -1)
if [[ "$unit" =~ ^r[0-9]+- ]]; then
  log "unit '$unit' matches the lease's MT pattern; run this under another unit name"
  exit 2
fi

log "waiting for $WAIT"
while ! grep -qE 'CHAIN_TERMINAL|CHAIN_FAILED_NO_REPLAY' "$WAIT" 2>/dev/null; do sleep 30; done
sleep 20  # let the lease release settle
if grep -q CHAIN_TERMINAL "$WAIT"; then
  log "$INTERRUPTED ended normally; the first queue continues it"
  exit 0
fi
STEP=""
for candidate in 096 064 032; do
  if [ -s "$ROOT/$INTERRUPTED/run/B01/$candidate.pt" ] && [ -f "$ROOT/$INTERRUPTED/run/B01/reload-$candidate.json" ]; then
    STEP=$((10#$candidate))
    break
  fi
done
[ -n "$STEP" ] || { log "no verified checkpoint in $INTERRUPTED; needs a decision"; exit 4; }
log "continuing $INTERRUPTED from step $STEP as $CONTINUED"
rc=1
for attempt in $(seq 120); do
  # shellcheck disable=SC2086
  "$PY" -I -B "$WORKER" controller --phase train --source-commit "$COMMIT" \
      --max-minutes 170 --timeout-s 9600 --resume-from "$INTERRUPTED" --resume-step "$STEP" \
      --train-batch "$CONTINUED" 2>"$ROOT/.b01-recover.stderr"
  rc=$?
  if [ "$rc" -eq 0 ]; then
    break
  fi
  if ! grep -q "busy" "$ROOT/.b01-recover.stderr"; then
    log "recovery failed rc=$rc; no retry"
    cat "$ROOT/.b01-recover.stderr" >&2
    exit "$rc"
  fi
  log "recovery deferred: GPU or shared locks busy (retry $attempt)"
  sleep 60
done
[ "$rc" -eq 0 ] || { log "recovery never ran rc=$rc"; exit "$rc"; }
# Raw git blobs carry no execute bit: start the queue through bash.
exec /usr/bin/bash "$SRC/scripts/r38_r5/b01/queue.sh" "$SRC" "$COMMIT" "$ROOT/$CONTINUED.chain_receipt.json" -- "$@"
