#!/usr/bin/env bash
# R38-R7 L01 stage: the zero check and the residual bound, the training of L4 and L3, the
# full-prefix generation of L0, L1, L3@32, L3@64, L4@32 and L4@64 on the my-zh screen rows,
# and the L01 analysis. It runs from the source of the L01 re-registration that closes the
# forward with the output norm (the first re-registration returned the residual stream; its
# check recorded that the base was not the plain path and would not have stopped on it). The
# check ran as version 2 and passed on the real model; it is not repeated. Version 6 of the
# script: training starts at v4 for both arms and generation reads v4, because the L4 training
# v3 ended CHAIN_FAILED_NO_REPLAY before its first update (its parameter-change probe compared
# a tensor moved to the CPU with the initial state left on the device; corrected in the worker).
# The stage before it is named by WAIT_UNIT.
# Same waiting and no-replay rules as the stage queue: a phase whose batch already ended
# CHAIN_TERMINAL is not repeated, and a training chain resumes its last PARTIAL batch.
#
# Do not stop this unit while a controller is running: the lease wrapper is a child of this
# unit, and killing it leaves a lease without a release record.
# Usage: r7_l01_queue.sh SOURCE_DIR COMMIT [WAIT_UNIT]
set -u
SRC="$1"; COMMIT="$2"; WAIT_UNIT="${3:-}"
PANEL=1
CHECK=2
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
ROOT=/home/cc/.cache/mt-pruning
L01_WORKER="$SRC/scripts/r38_r7/l01/l01_worker.py"
unit=$(sed -E 's#.*/([^/]+)\.service$#\1#' /proc/self/cgroup | tail -1)
if [[ "$unit" =~ ^r[0-9]+- ]]; then
  printf '%s unit %s matches the lease pattern\n' "$(date -u +%FT%TZ)" "$unit"; exit 2
fi
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
foreign() {
  local apps workflows
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  workflows=$(pgrep -af 'xmodel_ext.workflow|df1[0-9]_arms' | grep -v pgrep | grep -c .)
  echo $((apps + workflows))
}
run() {
  local name="$1" minutes="$2" timeout="$3" attempt=0 rc=1 quiet=0
  shift 3; [ "${1:-}" = "--" ] && shift
  rm -f "$ROOT/.r38-r7-$name-$$.stderr"
  while :; do
    if [ "$(foreign)" -gt 0 ]; then
      quiet=0; log "$name deferred: another project holds the GPU"; sleep 60; continue
    fi
    quiet=$((quiet + 1))
    if [ "$quiet" -lt 2 ]; then log "$name: GPU free; waiting for a quiet minute"; sleep 60; continue
    fi
    log "start $name"
    "$@" --source-commit "$COMMIT" --max-minutes "$minutes" --timeout-s "$timeout" \
      2>"$ROOT/.r38-r7-$name-$$.stderr"
    rc=$?
    quiet=0
    if [ "$rc" -eq 0 ]; then log "end $name"; return 0; fi
    if grep -q busy "$ROOT/.r38-r7-$name-$$.stderr" && [ "$attempt" -lt 240 ]; then
      attempt=$((attempt + 1)); log "$name deferred: busy ($attempt)"; sleep 60; continue
    fi
    log "end $name rc=$rc"; cat "$ROOT/.r38-r7-$name-$$.stderr" >&2; return "$rc"
  done
}
finished() {
  "$PY" -I -c 'import json,sys
try: d = json.load(open(sys.argv[1]))
except Exception: sys.exit(1)
sys.exit(0 if d.get("status") == "CHAIN_TERMINAL" else 1)' "$ROOT/$1.chain_receipt.json"
}
resume() { # batch name minutes timeout -- command...
  local batch="$1"; shift
  if finished "$batch"; then log "$batch already terminal; not repeated"; return 0; fi
  run "$@"
}
status_of() {
  "$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$1"
}
last_step_of() {
  "$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["last_step"])' "$1"
}
# A training chain runs versions until one ends COMPLETE; a later batch resumes the last
# PARTIAL_RESUMABLE one. At most five versions.
train_chain() { # first-version worker prefix label-prefix extra-arguments...
  local first="$1" worker="$2" prefix="$3" label="$4" rv=0 state step
  local v="$first"
  shift 4
  while :; do
    resume "$prefix-v$v" "$label-v$v" 175 10200 -- "$PY" -I -B "$worker" controller --phase train \
      --version "$v" --resume-version "$rv" "$@" || return $?
    state=$(status_of "$ROOT/$prefix-v$v/worker_receipt.json")
    step=$(last_step_of "$ROOT/$prefix-v$v/worker_receipt.json")
    log "$prefix-v$v: $state at update $step"
    [ "$state" = COMPLETE ] && return 0
    rv=$v; v=$((v + 1))
    [ "$v" -le $((first + 3)) ] || { log "$prefix chain too long; queue stops"; return 4; }
  done
}
analyze() { # label script out-name args...
  local label="$1" script="$2" out="$3"
  shift 3
  [ -d "$ROOT/$out" ] && { log "$out exists; analysis not repeated"; return 0; }
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 "$PYCPU" -I -B "$SRC/scripts/r38_r7/$script" \
    "$out" "$@" > "$ROOT/.r38-r7-$label-$$.json"
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    cat "$ROOT/.r38-r7-$label-$$.json"; rm -f "$ROOT/.r38-r7-$label-$$.json"
    log "$label failed; queue stops"; return 7
  fi
  tail -c 4000 "$ROOT/.r38-r7-$label-$$.json"; rm -f "$ROOT/.r38-r7-$label-$$.json"
}
if [ -n "$WAIT_UNIT" ]; then
  waited=0
  while systemctl --user is-active --quiet "$WAIT_UNIT" && [ "$waited" -lt 1500 ]; do
    sleep 60; waited=$((waited + 1))
  done
  log "waited ${waited} minutes for $WAIT_UNIT"
fi
# Torch-free preflight: the assets open.
"$PY" -I -B -c '
import sys; sys.path[:0] = sys.argv[1:6]
import panels, dataset_factory, b02_worker, l01_worker, baseline_worker
panel, preflight = panels.load_panels(int(sys.argv[6]))
rows, manifest = dataset_factory.load_dataset(1)
screen = baseline_worker.row_set(panel["rows"], "screen")
fit, _ = l01_worker.probe_rows(1)
print("panel", preflight["panel_sha256"][:16], "rows", len(panel["rows"]), "screen", len(screen), "dataset", manifest["train_sha256"][:16], "fit probe rows", len(fit))
' "$SRC/scripts/r38_r7/a03" "$SRC/scripts/r38_r7" "$SRC/scripts/r38_r7/a01" "$SRC/scripts/r38_r7/b02" \
  "$SRC/scripts/r38_r7/l01" "$PANEL" || exit 5
rm -f "$ROOT"/.r38-r7-*-"$$.stderr"

resume "r38-r7-l01-check-v$CHECK" l01-check 90 5100 -- "$PY" -I -B "$L01_WORKER" controller \
  --phase check --version "$CHECK" --grouped || exit $?
[ "$(status_of "$ROOT/r38-r7-l01-check-v$CHECK/worker_receipt.json")" = L01_ZERO_LOOP_EQUALS_BASE ] \
  || { log "L01 check failed; queue stops"; exit 3; }
log "L01 check passed"
# Training starts at v4 for both arms and generation reads v4: v3 of L4 is burned and v3 of L3
# was never run.
for arm in L4 L3; do
  train_chain 4 "$L01_WORKER" "r38-r7-l01-train-${arm,,}" "l01-train-${arm,,}" \
    --arm "$arm" --check-version "$CHECK" --grouped || exit $?
done
resume r38-r7-l01-generate-v2 l01-generate 175 10200 -- "$PY" -I -B "$L01_WORKER" controller --phase generate \
  --version 2 --train-version 4 --check-version "$CHECK" --grouped \
  --arms L0 L1 L3@32 L3@64 L4@32 L4@64 || exit $?
analyze l01-analysis l01/l01_analyze.py r38-r7-l01-derived-v2 2 "$PANEL" "$COMMIT" || exit $?
rm -f "$ROOT"/.r38-r7-*-"$$.stderr"
log "l01 stage complete"
