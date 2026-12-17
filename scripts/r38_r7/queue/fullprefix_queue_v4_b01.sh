#!/usr/bin/env bash
# R38-R7 B01 stage: the same-state expert capture on the real K64 and K128 (one bounded GPU
# batch) and the frozen reading of it on the CPU (numpy only). Same waiting and no-replay
# rules as the stage queue; a finished batch or an existing analysis is not repeated.
#
# Do not stop this unit while a controller is running: the lease wrapper is a child of this
# unit, and killing it leaves a lease without a release record.
# Usage: r7_b01_queue.sh SOURCE_DIR COMMIT [WAIT_UNIT]
set -u
SRC="$1"; COMMIT="$2"; WAIT_UNIT="${3:-}"
PANEL=1
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
ROOT=/home/cc/.cache/mt-pruning
B01_WORKER="$SRC/scripts/r38_r7/b01/same_state_worker.py"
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
# Torch-free preflight: the assets open and the retained-expert mask is the pinned one.
"$PY" -I -B -c '
import sys; sys.path[:0] = sys.argv[1:4]
import panels, dataset_factory, b01.same_state_worker as same_state
panel, preflight = panels.load_panels(int(sys.argv[4]))
rows, manifest = dataset_factory.load_dataset(1)
print("panel", preflight["panel_sha256"][:16], "dataset", manifest["train_sha256"][:16], "mask", {l: len(v) for l, v in same_state.load_mask().items()})
' "$SRC/scripts/r38_r7/a03" "$SRC/scripts/r38_r7" "$SRC/scripts/r38_r7/a01" "$PANEL" || exit 5
rm -f "$ROOT"/.r38-r7-*-"$$.stderr"

resume r38-r7-b01-same-state-v1 b01-same-state 75 4200 -- "$PY" -I -B "$B01_WORKER" controller \
  --phase same-state --version 1 --grouped || exit $?
analyze b01-same-state b01/same_state_analyze.py r38-r7-b01-same-state-derived-v1 1 "$COMMIT" || exit $?
rm -f "$ROOT"/.r38-r7-*-"$$.stderr"
log "b01 stage complete"
