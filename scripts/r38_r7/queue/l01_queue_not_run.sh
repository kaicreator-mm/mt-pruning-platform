#!/usr/bin/env bash
# R38-R7 L01 queue: after the B02 queue has finished, the zero check, training with resume
# across leases, full-prefix generation of L0, L1@32 and L1@64 on the my-zh screen rows, and
# the mechanical analysis.
#
# Do not stop this unit while a controller is running: the lease wrapper is a child of this
# unit, and killing it leaves a lease without a release record.
# Usage: r7_l01_queue.sh SOURCE_DIR COMMIT VERSION WAIT_UNIT
set -u
SRC="$1"; COMMIT="$2"; VERSION="${3:-1}"; WAIT_UNIT="${4:-}"
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
ROOT=/home/cc/.cache/mt-pruning
WORKER="$SRC/scripts/r38_r7/l01/l01_worker.py"
ANALYSIS="$SRC/scripts/r38_r7/l01/l01_analyze.py"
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
    if [ "$quiet" -lt 2 ]; then log "$name: GPU free; waiting for a quiet minute"; sleep 60; continue; fi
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
if [ -n "$WAIT_UNIT" ]; then
  waited=0
  while systemctl --user is-active --quiet "$WAIT_UNIT" && [ "$waited" -lt 720 ]; do
    sleep 60; waited=$((waited + 1))
  done
  log "waited ${waited} minutes for $WAIT_UNIT"
fi
# A phase whose batch already ended CHAIN_TERMINAL is not repeated: a queue can be restarted
# after a later phase failed, and phases stepped by hand are picked up where they are.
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
# Torch-free preflight: the panels and the dataset open and validate and the loop rows resolve.
"$PY" -I -B -c '
import sys; sys.path[:0] = sys.argv[1:6]
import panels, dataset_factory, b02_worker, l01_worker
batches, manifest = l01_worker.loop_rows(1)
rows, preflight = l01_worker.screen_rows(1)
print("batches", len(batches), "screen rows", len(rows), "dataset", manifest["train_sha256"][:16])
' "$SRC/scripts/r38_r7/a03" "$SRC/scripts/r38_r7" "$SRC/scripts/r38_r7/a01" "$SRC/scripts/r38_r7/b02" \
  "$SRC/scripts/r38_r7/l01" || exit 5
[ "${PREFLIGHT_ONLY:-}" = 1 ] && { log "preflight only"; exit 0; }
resume "r38-r7-l01-check-v$VERSION" l01-check 90 5100 -- "$PY" -I -B "$WORKER" controller --phase check --version "$VERSION" --grouped || exit $?
status=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' \
  "$ROOT/r38-r7-l01-check-v$VERSION/worker_receipt.json")
[ "$status" = L01_ZERO_LOOP_EQUALS_BASE ] || { log "l01 check $status; queue stops"; exit 3; }
v=1; rv=0
while :; do
  resume "r38-r7-l01-train-v$v" "l01-train-v$v" 175 10200 -- "$PY" -I -B "$WORKER" controller --phase train --version "$v" \
    --resume-version "$rv" --grouped || exit $?
  read -r state step < <("$PY" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["status"], d["last_step"])' \
    "$ROOT/r38-r7-l01-train-v$v/worker_receipt.json")
  log "L1 v$v: $state at update $step"
  [ "$state" = COMPLETE ] && break
  rv=$v; v=$((v + 1))
  [ "$v" -le 5 ] || { log "L1 training chain too long; queue stops"; exit 4; }
done
resume "r38-r7-l01-generate-v$VERSION" l01-generate 175 10200 -- "$PY" -I -B "$WORKER" controller --phase generate --version "$VERSION" --grouped \
  --arms L0 L1@64 L1@32 || exit $?
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 "$PYCPU" -I -B "$ANALYSIS" \
  "r38-r7-l01-derived-v$VERSION" "$VERSION" 1 "$COMMIT" > "$ROOT/.r38-r7-l01-analysis-$$.json" || {
  cat "$ROOT/.r38-r7-l01-analysis-$$.json"; log "analysis failed; queue stops"; exit 7; }
tail -c 6000 "$ROOT/.r38-r7-l01-analysis-$$.json"
rm -f "$ROOT/.r38-r7-l01-analysis-$$.json" "$ROOT"/.r38-r7-l01-*-"$$".stderr
log "L01 queue complete"
