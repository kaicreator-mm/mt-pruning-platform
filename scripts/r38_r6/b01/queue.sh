#!/usr/bin/env bash
# R38-R6 B01 sequential controller queue (resource-aware, no replay).
#
# Waits for a predecessor receipt, runs the difficulty probe under the lease, freezes the
# stage panel on the CPU, then runs each remaining job as its own no-replay controller run.
# A job is retried only while the GPU or the shared locks are busy (no claim is written in
# that case); the queue stops at the first failed chain.
#
# With the pinned forward the 128-update stage does not fit one lease; an arm then runs as
# two segments: updates 1-64 with `--stop-after 64 --version 1`, then updates 65-128 with
# `--version 2 --resume-from <the first segment's batch>`. The second segment also serves
# when a first one was ended early by the lease after its checkpoint; generation of the
# final checkpoint then reads `--version 2`. With the grouped path an arm fits one segment.
#
# Usage: queue.sh SOURCE_DIR SOURCE_COMMIT R5_TRAIN_BATCH WAIT_FOR_RECEIPT_OR_EMPTY --
#          "phase|minutes|timeout_s|extra arguments" ...
# R5_STEP (default 128) names the checkpoint of R5_TRAIN_BATCH every job starts from: the
# R5 candidate, whichever step of the ladder it is.
set -u
SRC="$1"; COMMIT="$2"; R5="$3"; WAIT="$4"
R5_STEP="${R5_STEP:-128}"
DIFFICULTY_VERSION="${DIFFICULTY_VERSION:-1}"   # raised when an earlier probe identity was used
shift 4
[ "${1:-}" = "--" ] || { echo "expected -- before jobs" >&2; exit 2; }
shift
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
WORKER="$SRC/scripts/r38_r6/b01/stage2_worker.py"
ROOT=/home/cc/.cache/mt-pruning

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
  if ! grep -q CHAIN_TERMINAL "$WAIT"; then
    log "predecessor chain failed; queue stops"
    exit 3
  fi
  sleep 20  # let the lease release settle
fi

# Every job in one function so the difficulty probe is retried like the rest.
run_job() {
  local phase="$1" minutes="$2" timeout="$3" extra="$4" attempt=0 rc=1
  rm -f "$ROOT/.r38-r6-b01-$phase-$$.stderr"  # only this job's stderr decides on "busy"
  while :; do
    log "start $phase ($extra)"
    # shellcheck disable=SC2086
    "$PY" -I -B "$WORKER" controller --phase "$phase" --source-commit "$COMMIT" --r5-batch "$R5" \
        --r5-step "$R5_STEP" \
        --max-minutes "$minutes" --timeout-s "$timeout" $extra 2>"$ROOT/.r38-r6-b01-$phase-$$.stderr"
    rc=$?
    if [ "$rc" -eq 0 ]; then
      log "end $phase"
      return 0
    fi
    if grep -q "busy" "$ROOT/.r38-r6-b01-$phase-$$.stderr" && [ "$attempt" -lt 240 ]; then
      attempt=$((attempt + 1))
      log "$phase deferred: GPU or shared locks busy (retry $attempt)"
      sleep 60
      continue
    fi
    log "end $phase rc=$rc; queue stops"
    cat "$ROOT/.r38-r6-b01-$phase-$$.stderr" >&2
    rm -f "$ROOT/.r38-r6-b01-$phase-$$.stderr"
    return "$rc"
  done
}

if [ "${PREP:-1}" = "1" ]; then
  # Teacher-forced NLL of every stage row under two states (344 forward passes): about 40
  # minutes with the pinned forward, 15 to 20 with the grouped one (DIFFICULTY_EXTRA=--grouped).
  run_job difficulty "${DIFFICULTY_MINUTES:-170}" "${DIFFICULTY_TIMEOUT:-9900}" \
      "${DIFFICULTY_EXTRA:-} --difficulty-version $DIFFICULTY_VERSION" || exit $?
  # The panel is built on the CPU from the finished probe; no lease is involved.
  PANEL_VERSION=$(ls "$ROOT" | grep -E '^r38-r6-b01-stage-panel-v[0-9]+$' | sed 's/.*-v//' | sort -n | tail -1)
  PANEL_VERSION=$(( ${PANEL_VERSION:-0} + 1 ))
  log "building stage panel v$PANEL_VERSION"
  "$PYCPU" -I -B "$WORKER" panel --source-commit "$COMMIT" --r5-batch "$R5" --r5-step "$R5_STEP" \
      --difficulty-version "$DIFFICULTY_VERSION" --version "$PANEL_VERSION" \
      || { log "stage panel failed; queue stops"; exit 4; }
else
  # A later queue trains and evaluates against a stage panel that already exists.
  PANEL_VERSION="${PANEL_VERSION:?set PANEL_VERSION when PREP=0}"
  log "using stage panel v$PANEL_VERSION"
fi

for job in "$@"; do
  IFS='|' read -r phase minutes timeout extra <<<"$job"
  run_job "$phase" "$minutes" "$timeout" "--panel-version $PANEL_VERSION $extra" || exit $?
done
rm -f "$ROOT"/.r38-r6-b01-*-$$".stderr"
log "queue complete"
