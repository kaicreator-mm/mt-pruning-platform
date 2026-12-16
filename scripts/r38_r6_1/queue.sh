#!/usr/bin/env bash
# R38-R6.1 sequential resource-aware queue. It never interrupts B02/B03/F01 and never starts
# after a failed predecessor. The start checkpoint is fixed for every job in this queue.
# Usage: queue.sh SOURCE_DIR SOURCE_COMMIT WAIT_FOR_RECEIPT START_BATCH START_STEP PANEL_VERSION
set -u
SRC="$1"; COMMIT="$2"; WAIT="$3"; START="$4"; STEP="$5"; PANEL_VERSION="$6"
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
ROOT=/home/cc/.cache/mt-pruning
MEMORY="$SRC/scripts/r38_r6_1/memory_worker.py"
LOOP="$SRC/scripts/r38_r6_1/loop_worker.py"
CHECK_VERSION="${CHECK_VERSION:-1}"
N01_VERSION="${N01_VERSION:-1}"
N02_VERSION="${N02_VERSION:-1}"
L01_VERSION="${L01_VERSION:-1}"

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
unit=$(sed -E 's#.*/([^/]+)\.service$#\1#' /proc/self/cgroup | tail -1)
if [[ "$unit" =~ ^r[0-9]+- ]]; then
  log "unit '$unit' matches the lease's MT pattern; run this under another unit name"
  exit 2
fi
if [ -n "$WAIT" ]; then
  log "waiting for $WAIT"
  while ! grep -qE 'CHAIN_TERMINAL|CHAIN_FAILED_NO_REPLAY' "$WAIT" 2>/dev/null; do sleep 30; done
  if ! grep -q CHAIN_TERMINAL "$WAIT"; then
    log "predecessor failed; R6.1 does not start"
    exit 3
  fi
  sleep 20
fi

run() {   # run NAME MINUTES TIMEOUT_S -- COMMAND...
  local name="$1" minutes="$2" timeout="$3" attempt=0 rc=1
  shift 3
  [ "${1:-}" = "--" ] && shift
  rm -f "$ROOT/.r38-r6-1-$name-$$.stderr"
  while :; do
    log "start $name"
    "$@" --source-commit "$COMMIT" --max-minutes "$minutes" --timeout-s "$timeout" \
        2>"$ROOT/.r38-r6-1-$name-$$.stderr"
    rc=$?
    if [ "$rc" -eq 0 ]; then log "end $name"; return 0; fi
    if grep -q "busy" "$ROOT/.r38-r6-1-$name-$$.stderr" && [ "$attempt" -lt 240 ]; then
      attempt=$((attempt + 1))
      log "$name deferred: GPU or shared locks busy (retry $attempt)"
      sleep 60
      continue
    fi
    log "end $name rc=$rc; queue stops"
    cat "$ROOT/.r38-r6-1-$name-$$.stderr" >&2
    rm -f "$ROOT/.r38-r6-1-$name-$$.stderr"
    return "$rc"
  done
}

# Real-file CPU checks before any lease.
for worker in "$MEMORY" "$LOOP"; do
  "$PYCPU" -I -B "$worker" preflight --source-commit "$COMMIT" --panel-version "$PANEL_VERSION" \
      --start-batch "$START" --start-step "$STEP" > "$ROOT/.r38-r6-1-preflight-$$.json" \
      || { cat "$ROOT/.r38-r6-1-preflight-$$.json"; log "CPU preflight failed; queue stops"; exit 5; }
  rm -f "$ROOT/.r38-r6-1-preflight-$$.json"
done
log "memory and L01 preflights passed; start $START $STEP"

if [ "${PREP_N03:-1}" = "1" ]; then
  log "N03 train-only grapheme/lexical diagnosis on the CPU"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 "$PYCPU" -I -B \
      "$SRC/scripts/r38_r6_1/grapheme_memory.py" prepare --source-commit "$COMMIT" \
      --version "${N03_VERSION:-1}" --panel-version "$PANEL_VERSION" \
      > "$ROOT/.r38-r6-1-n03-$$.json" || {
    cat "$ROOT/.r38-r6-1-n03-$$.json"; log "N03 preparation failed; queue stops"; exit 6; }
  rm -f "$ROOT/.r38-r6-1-n03-$$.json"
fi

if [ ! -f "$ROOT/r38-r6-1-moecheck-v3/moecheck.json" ]; then
  run grouped-moecheck "${MOECHECK_MINUTES:-150}" "${MOECHECK_TIMEOUT:-8700}" -- \
      "$PY" -I -B "$SRC/scripts/r38_r6_1/moe_worker.py" controller --phase moecheck \
      --step 128 --moe-samples 8 || exit $?
else
  log "using the existing grouped-MoE check"
fi
python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["status"] == "GROUPED_MOE_BITWISE_EQUAL_TO_PINNED", d["status"]' \
    "$ROOT/r38-r6-1-moecheck-v3/moecheck.json" || { log "grouped MoE check did not pass; queue stops"; exit 6; }

run memory-check "${CHECK_MINUTES:-150}" "${CHECK_TIMEOUT:-8700}" -- \
    "$PY" -I -B "$MEMORY" controller --phase check --experiment n01 --version "$CHECK_VERSION" \
    --panel-version "$PANEL_VERSION" --start-batch "$START" --start-step "$STEP" --grouped || exit $?
run n01-generate "${GENERATE_MINUTES:-175}" "${GENERATE_TIMEOUT:-10200}" -- \
    "$PY" -I -B "$MEMORY" controller --phase generate --experiment n01 --version "$N01_VERSION" \
    --panel-version "$PANEL_VERSION" --check-version "$CHECK_VERSION" \
    --start-batch "$START" --start-step "$STEP" --grouped || exit $?
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 "$PYCPU" -I -B \
    "$SRC/scripts/r38_r6_1/analyze_memory.py" \
    "r38-r6-1-n01-derived-v$N01_VERSION" n01 "$PANEL_VERSION" \
    "r38-r6-1-n01-generate-v$N01_VERSION" > "$ROOT/.r38-r6-1-n01-analysis-$$.json" \
    || { cat "$ROOT/.r38-r6-1-n01-analysis-$$.json"; log "N01 analysis failed; queue stops"; exit 6; }
run n02-generate "${GENERATE_MINUTES:-175}" "${GENERATE_TIMEOUT:-10200}" -- \
    "$PY" -I -B "$MEMORY" controller --phase generate --experiment n02 --version "$N02_VERSION" \
    --panel-version "$PANEL_VERSION" --check-version "$CHECK_VERSION" \
    --start-batch "$START" --start-step "$STEP" --grouped || exit $?
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 "$PYCPU" -I -B \
    "$SRC/scripts/r38_r6_1/analyze_memory.py" \
    "r38-r6-1-n02-derived-v$N02_VERSION" n02 "$PANEL_VERSION" \
    "r38-r6-1-n02-generate-v$N02_VERSION" > "$ROOT/.r38-r6-1-n02-analysis-$$.json" \
    || { cat "$ROOT/.r38-r6-1-n02-analysis-$$.json"; log "N02 analysis failed; queue stops"; exit 7; }
if python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("eligible_for_generation") else 1)'     "$ROOT/r38-r6-1-n03-lexical-v${N03_VERSION:-1}/result.json" 2>/dev/null; then
  run n03-generate "${GENERATE_MINUTES:-175}" "${GENERATE_TIMEOUT:-10200}" --       "$PY" -I -B "$MEMORY" controller --phase generate --experiment n03 --version "${N03_VERSION:-1}"       --panel-version "$PANEL_VERSION" --check-version "$CHECK_VERSION" --n03-version "${N03_VERSION:-1}"       --start-batch "$START" --start-step "$STEP" --grouped || exit $?
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 "$PYCPU" -I -B       "$SRC/scripts/r38_r6_1/analyze_memory.py"       "r38-r6-1-n03-derived-v${N03_VERSION:-1}" n03 "$PANEL_VERSION"       "r38-r6-1-n03-generate-v${N03_VERSION:-1}" > "$ROOT/.r38-r6-1-n03-analysis-$$.json"       || { cat "$ROOT/.r38-r6-1-n03-analysis-$$.json"; log "N03 analysis failed; queue stops"; exit 8; }
else
  log "N03 has no generation-eligible lexical memory; no hint generation"
fi
run l01-diagnose "${L01_MINUTES:-150}" "${L01_TIMEOUT:-8700}" -- \
    "$PY" -I -B "$LOOP" controller --version "$L01_VERSION" --panel-version "$PANEL_VERSION" \
    --start-batch "$START" --start-step "$STEP" --grouped || exit $?
rm -f "$ROOT"/.r38-r6-1-*-"$$".stderr "$ROOT"/.r38-r6-1-n0*-analysis-$$.json
log "queue complete"
