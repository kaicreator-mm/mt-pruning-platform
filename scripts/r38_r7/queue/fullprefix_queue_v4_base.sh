#!/usr/bin/env bash
# R38-R7 base stage: the native T1 on all 192 rows, S1 on SCREEN-64 and the baseline analysis.
# Split out of the post stage (fullprefix_queue_v3.sh) so that the L01 chain can run later from
# its own source: the L01 registered there compared its residual loop with the base only, and
# the specification asks for a matched direct adapter and the bare loop beside it. Same
# waiting and no-replay rules as the stage queue. T0 is finished and is not repeated.
#
# Do not stop this unit while a controller is running: the lease wrapper is a child of this
# unit, and killing it leaves a lease without a release record.
# Usage: r7_base_queue.sh SOURCE_DIR COMMIT A03_VERSION [WAIT_UNIT]
set -u
SRC="$1"; COMMIT="$2"; A03="${3:-3}"; WAIT_UNIT="${4:-}"
PANEL=1
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
ROOT=/home/cc/.cache/mt-pruning
A03_WORKER="$SRC/scripts/r38_r7/a03/baseline_worker.py"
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
  while systemctl --user is-active --quiet "$WAIT_UNIT" && [ "$waited" -lt 720 ]; do
    sleep 60; waited=$((waited + 1))
  done
  log "waited ${waited} minutes for $WAIT_UNIT"
fi
# Torch-free preflight: the assets open.
"$PY" -I -B -c '
import sys; sys.path[:0] = sys.argv[1:4]
import panels, dataset_factory, baseline_worker
panel, preflight = panels.load_panels(int(sys.argv[4]))
rows, manifest = dataset_factory.load_dataset(1)
screen = baseline_worker.row_set(panel["rows"], "screen")
print("panel", preflight["panel_sha256"][:16], "rows", len(panel["rows"]), "screen", len(screen), "dataset", manifest["train_sha256"][:16])
' "$SRC/scripts/r38_r7/a03" "$SRC/scripts/r38_r7" "$SRC/scripts/r38_r7/a01" "$PANEL" || exit 5
rm -f "$ROOT"/.r38-r7-*-"$$.stderr"

resume "r38-r7-a03-native-t0-v$A03" a03-native-t0 170 9900 -- "$PY" -I -B "$A03_WORKER" controller \
  --phase native --version "$A03" --panel-version "$PANEL" --arms T0 || exit $?
resume "r38-r7-a03-native-t1-v$A03" a03-native-t1 170 9900 -- "$PY" -I -B "$A03_WORKER" controller \
  --phase native --version "$A03" --panel-version "$PANEL" --arms T1 || exit $?
resume "r38-r7-a03-torch-s1-screen-v$A03" a03-s1-screen 175 10200 -- "$PY" -I -B "$A03_WORKER" controller \
  --phase torch --version "$A03" --panel-version "$PANEL" --arms S1 --rows screen --grouped || exit $?
analyze a03-analysis a03/analyze_baselines.py "r38-r7-a03-baselines-derived-v$A03" "$A03" "$PANEL" "$COMMIT" \
  || exit $?
log "base stage complete"
