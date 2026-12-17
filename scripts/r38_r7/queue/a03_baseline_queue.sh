#!/usr/bin/env bash
# R38-R7 A03 baselines: after the N01/N02 queue has finished, the decoder check of the new
# development panels, then S0/S1 (cached decoder), T0/T1 (native server) and the mechanical
# analysis. Resource-aware, no replay, one frozen start.
#
# Do not stop this unit while a controller is running: the lease wrapper is a child of this
# unit, and killing it leaves a lease without a release record.
# Usage: r7_a03_baseline_queue.sh SOURCE_DIR COMMIT VERSION PANEL_VERSION [WAIT_UNIT]
set -u
SRC="$1"; COMMIT="$2"; VERSION="${3:-1}"; PANEL_VERSION="${4:-1}"; WAIT_UNIT="${5:-}"
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
ROOT=/home/cc/.cache/mt-pruning
WORKER="$SRC/scripts/r38_r7/a03/baseline_worker.py"
ANALYSIS="$SRC/scripts/r38_r7/a03/analyze_baselines.py"
unit=$(sed -E 's#.*/([^/]+)\.service$#\1#' /proc/self/cgroup | tail -1)
if [[ "$unit" =~ ^r[0-9]+- ]]; then
  printf '%s unit %s matches the lease pattern\n' "$(date -u +%FT%TZ)" "$unit"; exit 2
fi
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
# Another project may pause between pipeline stages with the GPU briefly free, so its
# workflow processes count as busy too, and the GPU must stay free for a full minute.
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
# Let the running N01/N02 queue finish first; it releases the GPU after every lease part.
if [ -n "$WAIT_UNIT" ]; then
  waited=0
  while systemctl --user is-active --quiet "$WAIT_UNIT" && [ "$waited" -lt 360 ]; do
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
# Torch-free preflight: the frozen panels open and validate.
"$PY" -I -B -c '
import sys; sys.path[:0] = sys.argv[1:3]
import panels
panel, preflight = panels.load_panels(int(sys.argv[3]))
print("panel", preflight["panel_sha256"][:16], "rows", len(panel["rows"]), "screen", sum(r["screen"] for r in panel["rows"]))
' "$SRC/scripts/r38_r7/a03" "$SRC/scripts/r38_r7" "$PANEL_VERSION" || exit 5
[ "${PREFLIGHT_ONLY:-}" = 1 ] && { log "preflight only"; exit 0; }
resume "r38-r7-a03-kvcheck-v$VERSION" a03-kvcheck 60 3300 -- "$PY" -I -B "$WORKER" controller --phase kvcheck --version "$VERSION" \
  --panel-version "$PANEL_VERSION" --grouped || exit $?
status=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' \
  "$ROOT/r38-r7-a03-kvcheck-v$VERSION/worker_receipt.json")
case "$status" in
  KV_CACHE_TOKEN_IDENTICAL_ON_PANEL|KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES) log "kvcheck $status";;
  *) log "kvcheck $status: the cached decoder is not admitted for these panels; queue stops"; exit 3;;
esac
resume "r38-r7-a03-torch-v$VERSION" a03-torch 175 10200 -- "$PY" -I -B "$WORKER" controller --phase torch --version "$VERSION" \
  --panel-version "$PANEL_VERSION" --kvcheck-version "$VERSION" --grouped || exit $?
resume "r38-r7-a03-native-t0-v$VERSION" a03-native-t0 170 9900 -- "$PY" -I -B "$WORKER" controller --phase native --version "$VERSION" \
  --panel-version "$PANEL_VERSION" --arms T0 || exit $?
resume "r38-r7-a03-native-t1-v$VERSION" a03-native-t1 170 9900 -- "$PY" -I -B "$WORKER" controller --phase native --version "$VERSION" \
  --panel-version "$PANEL_VERSION" --arms T1 || exit $?
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 "$PYCPU" -I -B "$ANALYSIS" \
  "r38-r7-a03-baselines-derived-v$VERSION" "$VERSION" "$PANEL_VERSION" "$COMMIT" \
  > "$ROOT/.r38-r7-a03-analysis-$$.json" || {
  cat "$ROOT/.r38-r7-a03-analysis-$$.json"; log "analysis failed; queue stops"; exit 7; }
tail -c 6000 "$ROOT/.r38-r7-a03-analysis-$$.json"
rm -f "$ROOT/.r38-r7-a03-analysis-$$.json" "$ROOT"/.r38-r7-a03-*-"$$".stderr
log "A03 baseline queue complete"
