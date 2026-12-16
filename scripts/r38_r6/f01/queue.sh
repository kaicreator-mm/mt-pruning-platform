#!/usr/bin/env bash
# R38-R6 F01 sequential controller queue (resource-aware, no replay).
#
# With PREP=1 (the default): the evaluation panel on the CPU, rebuilt from the research
# contract. PREP=0 needs PANEL_VERSION. Then, in order: the decoder check of this panel with
# the R5 best checkpoint, the original K128, the generation of the R5 best checkpoint, and
# the generation of the R6 best checkpoint when it is another one — each its own no-replay
# controller run. STAGES (default kvcheck,k128,r5,r6) selects a prefix of that order.
# A job is retried only while the GPU or the shared locks are busy (no claim is written in
# that case); the queue stops at the first failed chain.
#
# Usage: queue.sh SOURCE_DIR SOURCE_COMMIT WAIT_FOR_RECEIPT_OR_EMPTY R5_BATCH R5_STEP [R6_BATCH R6_STEP]
# The queue starts only after every training batch of R6 has ended; the final comparison
# never feeds a later training run.
set -u
SRC="$1"; COMMIT="$2"; WAIT="$3"; R5="$4"; R5_STEP="$5"
if [ $# -gt 5 ]; then R6="$6"; R6_STEP="$7"; else R6="$R5"; R6_STEP="$R5_STEP"; fi
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
WORKER="$SRC/scripts/r38_r6/f01/eval_worker.py"
ROOT=/home/cc/.cache/mt-pruning
PANEL_VERSION="${PANEL_VERSION:-0}"
KVCHECK_VERSION="${KVCHECK_VERSION:-1}"
STAGES="${STAGES:-kvcheck,k128,r5,r6}"

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

# The shared lease counts every active unit named rNN-... as running MT work and refuses
# new batches while one is active: a queue must never run under such a name.
unit=$(sed -E 's#.*/([^/]+)\.service$#\1#' /proc/self/cgroup | tail -1)
if [[ "$unit" =~ ^r[0-9]+- ]]; then
  log "unit '$unit' matches the lease's MT pattern; run this under another unit name"
  exit 2
fi

if [ -n "$WAIT" ]; then
  log "waiting for $WAIT"
  while ! grep -qE 'CHAIN_TERMINAL|CHAIN_FAILED_NO_REPLAY' "$WAIT" 2>/dev/null; do sleep 30; done
  if ! grep -q CHAIN_TERMINAL "$WAIT"; then
    log "the predecessor chain failed; the final comparison waits for a resolved R6; queue stops"
    exit 3
  fi
  sleep 20  # let the lease release settle
fi

run() {   # run NAME MINUTES TIMEOUT_S -- COMMAND...
  local name="$1" minutes="$2" timeout="$3" attempt=0 rc=1
  shift 3
  [ "${1:-}" = "--" ] && shift
  rm -f "$ROOT/.r38-r6-f01-$name-$$.stderr"  # only this job's stderr decides on "busy"
  while :; do
    log "start $name"
    # shellcheck disable=SC2086
    "$@" --source-commit "$COMMIT" --max-minutes "$minutes" --timeout-s "$timeout" \
        2>"$ROOT/.r38-r6-f01-$name-$$.stderr"
    rc=$?
    if [ "$rc" -eq 0 ]; then
      log "end $name"
      return 0
    fi
    if grep -q "busy" "$ROOT/.r38-r6-f01-$name-$$.stderr" && [ "$attempt" -lt 240 ]; then
      attempt=$((attempt + 1))
      log "$name deferred: GPU or shared locks busy (retry $attempt)"
      sleep 60
      continue
    fi
    log "end $name rc=$rc; queue stops"
    cat "$ROOT/.r38-r6-f01-$name-$$.stderr" >&2
    rm -f "$ROOT/.r38-r6-f01-$name-$$.stderr"
    return "$rc"
  done
}

has() { case ",$STAGES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

if [ "${PREP:-1}" = "1" ]; then
  PANEL_VERSION=$(( ${PANEL_VERSION:-0} + 1 ))
  log "building the evaluation panel v$PANEL_VERSION"
  "$PYCPU" -I -B "$WORKER" panel --source-commit "$COMMIT" --version "$PANEL_VERSION" \
      || { log "evaluation panel failed; queue stops"; exit 4; }
else
  # A later queue runs against an evaluation panel that already exists.
  PANEL_VERSION="${PANEL_VERSION:?set PANEL_VERSION when PREP=0}"
  log "using evaluation panel v$PANEL_VERSION"
fi

PREFLIGHT="$ROOT/.r38-r6-f01-preflight-$$.json"
"$PYCPU" -I -B "$WORKER" preflight --source-commit "$COMMIT" --panel-version "$PANEL_VERSION" \
    --kvcheck-version "$KVCHECK_VERSION" --r5-batch "$R5" --r5-step "$R5_STEP" \
    --r6-batch "$R6" --r6-step "$R6_STEP" > "$PREFLIGHT" \
    || { cat "$PREFLIGHT"; log "preflight failed; queue stops"; exit 5; }
rm -f "$PREFLIGHT"
log "preflight passed (panel v$PANEL_VERSION; R5 $R5 $R5_STEP; R6 $R6 $R6_STEP)"

if has kvcheck; then
  run kvcheck "${KVCHECK_MINUTES:-150}" "${KVCHECK_TIMEOUT:-8700}" -- \
      "$PY" -I -B "$WORKER" controller --phase kvcheck --version "$KVCHECK_VERSION" \
      --panel-version "$PANEL_VERSION" --grouped \
      --checkpoint-batch "$R5" --checkpoint-step "$R5_STEP" || exit $?
fi
if has k128; then
  run k128 "${K128_MINUTES:-170}" "${K128_TIMEOUT:-9900}" -- \
      "$PY" -I -B "$WORKER" controller --phase k128 --version 1 --panel-version "$PANEL_VERSION" || exit $?
fi
for system in r5 r6; do
  has "$system" || continue
  batch="$R5"; step="$R5_STEP"
  if [ "$system" = r6 ]; then batch="$R6"; step="$R6_STEP"; fi
  if [ "$system" = r6 ] && [ "$batch" = "$R5" ] && [ "$step" = "$R5_STEP" ]; then
    log "the R6 best is the R5 best ($R5 $R5_STEP): one generation covers both"
    continue
  fi
  run "$system-generate-s$step" "${GENERATE_MINUTES:-175}" "${GENERATE_TIMEOUT:-10200}" -- \
      "$PY" -I -B "$WORKER" controller --phase generate --system "$system" --panel-version "$PANEL_VERSION" \
      --kvcheck-version "$KVCHECK_VERSION" --grouped \
      --checkpoint-batch "$batch" --checkpoint-step "$step" || exit $?
done
rm -f "$ROOT"/.r38-r6-f01-*-"$$".stderr
log "queue complete"
