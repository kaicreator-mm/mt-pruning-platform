#!/usr/bin/env bash
# R38-R7 B02 queue: after the A03 baseline queue has finished, the routing profile (F4
# selection and first Expert Capability Map), the zero/decoder check, training of F2, F3 and
# F4 with resume across leases, generation on SCREEN-64 and the mechanical analysis.
#
# Do not stop this unit while a controller is running: the lease wrapper is a child of this
# unit, and killing it leaves a lease without a release record.
# Usage: r7_b02_queue.sh SOURCE_DIR COMMIT VERSION WAIT_UNIT [PROFILE_VERSION] [BASELINE_VERSION]
#   BASELINE_VERSION (default 1): the A03 baseline chain that the F2 decoder check and the analysis read.
#   PROFILE_VERSION (default VERSION): the profile batch the later phases read. The first
#   profile batch (v1) failed in the worker's argument parsing before any GPU work.
set -u
SRC="$1"; COMMIT="$2"; VERSION="${3:-1}"; WAIT_UNIT="${4:-}"; PROFILE_VERSION="${5:-$VERSION}"; BASELINE_VERSION="${6:-1}"
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
ROOT=/home/cc/.cache/mt-pruning
WORKER="$SRC/scripts/r38_r7/b02/b02_worker.py"
ANALYSIS="$SRC/scripts/r38_r7/b02/b02_analyze.py"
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
  while systemctl --user is-active --quiet "$WAIT_UNIT" && [ "$waited" -lt 480 ]; do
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
# Torch-free preflight: the panels and the dataset open and validate.
"$PY" -I -B -c '
import sys; sys.path[:0] = sys.argv[1:5]
import panels, dataset_factory, b02_worker
panel, preflight = panels.load_panels(1)
rows, manifest = dataset_factory.load_dataset(1)
print("panel", preflight["panel_sha256"][:16], "rows", len(panel["rows"]), "dataset", manifest["train_sha256"][:16], len(rows))
' "$SRC/scripts/r38_r7/a03" "$SRC/scripts/r38_r7" "$SRC/scripts/r38_r7/a01" "$SRC/scripts/r38_r7/b02" || exit 5
[ "${PREFLIGHT_ONLY:-}" = 1 ] && { log "preflight only"; exit 0; }
resume "r38-r7-b02-profile-v$PROFILE_VERSION" b02-profile 90 5100 -- "$PY" -I -B "$WORKER" controller --phase profile --version "$PROFILE_VERSION" --grouped || exit $?
resume "r38-r7-b02-check-v$VERSION" b02-check 90 5100 -- "$PY" -I -B "$WORKER" controller --phase check --version "$VERSION" \
  --profile-version "$PROFILE_VERSION" --grouped || exit $?
status=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' \
  "$ROOT/r38-r7-b02-check-v$VERSION/worker_receipt.json")
case "$status" in
  KV_CACHE_TOKEN_IDENTICAL_ON_PANEL|KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES) log "b02 check $status";;
  *) log "b02 check $status: the composite decoder is not admitted; queue stops"; exit 3;;
esac
for arm in F2 F3 F4; do
  v=1; rv=0
  while :; do
    resume "r38-r7-b02-train-${arm,,}-v$v" "b02-train-${arm,,}-v$v" 175 10200 -- "$PY" -I -B "$WORKER" controller --phase train --arm "$arm" \
      --version "$v" --resume-version "$rv" --profile-version "$PROFILE_VERSION" --grouped || exit $?
    read -r state step < <("$PY" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["status"], d["last_step"])' \
      "$ROOT/r38-r7-b02-train-${arm,,}-v$v/worker_receipt.json")
    log "$arm v$v: $state at update $step"
    [ "$state" = COMPLETE ] && break
    rv=$v; v=$((v + 1))
    [ "$v" -le 5 ] || { log "$arm training chain too long; queue stops"; exit 4; }
  done
done
resume "r38-r7-b02-generate-v$VERSION" b02-generate 175 10200 -- "$PY" -I -B "$WORKER" controller --phase generate --version "$VERSION" \
  --profile-version "$PROFILE_VERSION" --baseline-version "$BASELINE_VERSION" --grouped \
  --arms F0 F2@64 F3@64 F4@64 F2@32 F3@32 F4@32 || exit $?
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 "$PYCPU" -I -B "$ANALYSIS" \
  "r38-r7-b02-derived-v$VERSION" "$VERSION" 1 "$BASELINE_VERSION" "$COMMIT" > "$ROOT/.r38-r7-b02-analysis-$$.json" || {
  cat "$ROOT/.r38-r7-b02-analysis-$$.json"; log "analysis failed; queue stops"; exit 7; }
tail -c 8000 "$ROOT/.r38-r7-b02-analysis-$$.json"
rm -f "$ROOT/.r38-r7-b02-analysis-$$.json" "$ROOT"/.r38-r7-b02-*-"$$".stderr
log "B02 queue complete"
