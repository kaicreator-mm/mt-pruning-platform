#!/usr/bin/env bash
# R38-R6 B02 sequential controller queue (resource-aware, no replay).
#
# With PREP=1 (the default): the K128 teacher-probability capture on the training sources
# (about 15 minutes), then the distillation panel on the CPU. PREP=0 needs PANEL_VERSION.
# Then, for every arm named after `--`: one training segment, the generation of its last
# checkpoint, the generation of its middle one — each its own no-replay controller run.
# A job is retried only while the GPU or the shared locks are busy (no claim is written in
# that case); the queue stops at the first failed chain.
#
# Usage: queue.sh SOURCE_DIR SOURCE_COMMIT START_BATCH START_STEP WAIT_FOR_RECEIPT_OR_EMPTY -- [ARM ...|prep]
# START_BATCH and START_STEP name the B01 result model every arm starts from. `prep` runs the
# capture and the panel only: the arms are queued once the B01 result model is chosen.
set -u
SRC="$1"; COMMIT="$2"; START="$3"; START_STEP="$4"; WAIT="$5"
shift 5
[ "${1:-}" = "--" ] || { echo "expected -- before arms" >&2; exit 2; }
shift
# An empty word (an empty WAIT argument passed on by a caller) names no arm.
kept=()
for word in "$@"; do [ -n "$word" ] && kept+=("$word"); done
set -- ${kept[@]+"${kept[@]}"}
PREP_ONLY=0
if [ "${1:-}" = "prep" ]; then
  [ "${PREP:-1}" = "1" ] || { echo "prep needs PREP=1" >&2; exit 2; }
  PREP_ONLY=1
  shift
fi
[ $# -gt 0 ] || set -- teacher reference selected mixed
for arm in "$@"; do
  case "$arm" in teacher|reference|selected|mixed) ;; *) echo "unknown arm: $arm" >&2; exit 2 ;; esac
done
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
WORKER="$SRC/scripts/r38_r6/b02/distill_worker.py"
CAPTURE="$SRC/scripts/r38_r6/b02/teacher_logprobs.py"
ROOT=/home/cc/.cache/mt-pruning
PANEL_VERSION="${PANEL_VERSION:-0}"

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
    log "predecessor chain failed; queue stops"
    exit 3
  fi
  sleep 20  # let the lease release settle
fi

# Every job in one function so a busy GPU is waited for in the same way.
run() {   # run NAME MINUTES TIMEOUT_S -- COMMAND...
  local name="$1" minutes="$2" timeout="$3" attempt=0 rc=1
  shift 3
  [ "${1:-}" = "--" ] && shift
  rm -f "$ROOT/.r38-r6-b02-$name-$$.stderr"  # only this job's stderr decides on "busy"
  while :; do
    log "start $name"
    # shellcheck disable=SC2086
    "$@" --source-commit "$COMMIT" --max-minutes "$minutes" --timeout-s "$timeout" \
        2>"$ROOT/.r38-r6-b02-$name-$$.stderr"
    rc=$?
    if [ "$rc" -eq 0 ]; then
      log "end $name"
      return 0
    fi
    if grep -q "busy" "$ROOT/.r38-r6-b02-$name-$$.stderr" && [ "$attempt" -lt 240 ]; then
      attempt=$((attempt + 1))
      log "$name deferred: GPU or shared locks busy (retry $attempt)"
      sleep 60
      continue
    fi
    log "end $name rc=$rc; queue stops"
    cat "$ROOT/.r38-r6-b02-$name-$$.stderr" >&2
    rm -f "$ROOT/.r38-r6-b02-$name-$$.stderr"
    return "$rc"
  done
}

if [ "${PREP:-1}" = "1" ]; then
  # The original K128 on the 110 training prompts with its top-8 probabilities (no lease before
  # its own controller admits one; about 15 minutes on the GPU).
  run capture "${CAPTURE_MINUTES:-60}" "${CAPTURE_TIMEOUT:-3300}" -- \
      "$PY" -I -B "$CAPTURE" controller || exit $?
  PANEL_VERSION=$(ls "$ROOT" | grep -E '^r38-r6-b02-panel-v[0-9]+$' | sed 's/.*-v//' | sort -n | tail -1)
  PANEL_VERSION=$(( ${PANEL_VERSION:-0} + 1 ))
  log "building distillation panel v$PANEL_VERSION"
  "$PYCPU" -I -B "$WORKER" panel --source-commit "$COMMIT" --version "$PANEL_VERSION" \
      || { log "distillation panel failed; queue stops"; exit 4; }
else
  # A later queue runs against a distillation panel that already exists.
  PANEL_VERSION="${PANEL_VERSION:?set PANEL_VERSION when PREP=0}"
  log "using distillation panel v$PANEL_VERSION"
fi

if [ "$PREP_ONLY" = "1" ]; then
  log "preparation complete: distillation panel v$PANEL_VERSION"
  exit 0
fi

LAST=$((START_STEP + 128)); MIDDLE=$((START_STEP + 64))
for arm in "$@"; do
  extra="--panel-version $PANEL_VERSION --arm $arm --start-batch $START --start-step $START_STEP"
  run "$arm-train" "${TRAIN_MINUTES:-170}" "${TRAIN_TIMEOUT:-9900}" -- \
      "$PY" -I -B "$WORKER" controller --phase train $extra --grouped || exit $?
  run "$arm-generate-s$LAST" "${GENERATE_MINUTES:-45}" "${GENERATE_TIMEOUT:-2700}" -- \
      "$PY" -I -B "$WORKER" controller --phase generate $extra --step "$LAST" --grouped || exit $?
  run "$arm-generate-s$MIDDLE" "${GENERATE_MINUTES:-45}" "${GENERATE_TIMEOUT:-2700}" -- \
      "$PY" -I -B "$WORKER" controller --phase generate $extra --step "$MIDDLE" --grouped || exit $?
done
rm -f "$ROOT"/.r38-r6-b02-*-"$$".stderr
log "queue complete"
