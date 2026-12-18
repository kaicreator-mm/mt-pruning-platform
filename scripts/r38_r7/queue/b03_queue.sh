#!/usr/bin/env bash
# R38-R7 B03/B04 stage: the fixed-64-expert candidate of the same-state reading. The CPU
# build (b03/candidate_build.py) reads the frozen reading r38-r7-b01-same-state-derived-vN
# (TARGET both: E1 and B4) or the direction-specific reading
# r38-r7-b01-same-state-directional-vN (TARGET zh-my: E2, computed here first when it does
# not exist) and exits 3 when the reading proposes no candidate: this queue then ends
# without touching the GPU. A built candidate runs with its control N0 through the native flex runtime on
# SCREEN-64 in one bounded batch, and the mechanical analysis runs on the CPU. Same waiting
# and no-replay rules as the stage queue; a finished batch or an existing analysis is not
# repeated. The authored semantic review is not part of this queue.
#
# Do not stop this unit while a controller is running: the lease wrapper is a child of this
# unit, and killing it leaves a lease without a release record.
# Usage: r7_b03_queue.sh SOURCE_DIR COMMIT [WAIT_UNIT] [VERSION] [TARGET] [READING_VERSION] [CAPTURE_COMMIT]
#   VERSION numbers the candidate, native and derived batches (v1 stopped in the build on
#   two bias steps over one row; v2 is the first GPU screen); READING_VERSION the capture;
#   CAPTURE_COMMIT the commit of the capture a reading belongs to (default: COMMIT).
set -u
SRC="$1"; COMMIT="$2"; WAIT_UNIT="${3:-}"; VERSION="${4:-1}"; TARGET="${5:-both}"; READING="${6:-1}"; CAPTURE="${7:-$COMMIT}"
PANEL=1
BASELINE=3
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
ROOT=/home/cc/.cache/mt-pruning
WORKER="$SRC/scripts/r38_r7/b03/candidate_worker.py"
CANDIDATE="r38-r7-b03-candidate-v$VERSION"
DIRECTIONAL="r38-r7-b01-same-state-directional-v$READING"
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
# Torch-free preflight: the panel opens and the controller accepts the command this queue
# issues, before any candidate is built or any lease is acquired.
"$PY" -I -B -c '
import sys; sys.path[:0] = sys.argv[1:4]
import panels, common, b03.candidate_worker as candidate
panel, preflight = panels.load_panels(int(sys.argv[4]))
common.admitted_worker_command(sys.argv[5], sys.argv[6], sys.argv[7], ["--phase", "native", "--version", sys.argv[8]])
print("panel", preflight["panel_sha256"][:16], "screen rows", sum(r["screen"] for r in panel["rows"]),
      "batch", candidate.BATCHES["native"] % int(sys.argv[8]))
' "$SRC/scripts/r38_r7" "$SRC/scripts/r38_r7/a03" "$SRC/scripts/r38_r7/a01" "$PANEL" \
  "$WORKER" "r38-r7-b03-native-v$VERSION" "$COMMIT" "$VERSION" || exit 5
rm -f "$ROOT"/.r38-r7-*-"$$.stderr"

if [ "$TARGET" = zh-my ] && [ ! -d "$ROOT/$DIRECTIONAL" ]; then
  log "directional reading $DIRECTIONAL (CPU)"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 "$PYCPU" -I -B \
    "$SRC/scripts/r38_r7/b01/same_state_direction.py" "$DIRECTIONAL" "$READING" "$CAPTURE" \
    > "$ROOT/.r38-r7-b01-directional-$$.json"
  rc=$?
  tail -c 2000 "$ROOT/.r38-r7-b01-directional-$$.json"; rm -f "$ROOT/.r38-r7-b01-directional-$$.json"
  [ "$rc" -eq 0 ] || { log "directional reading failed rc=$rc; queue stops"; exit "$rc"; }
fi
if [ ! -f "$ROOT/$CANDIDATE/candidate.json" ]; then
  [ -e "$ROOT/$CANDIDATE" ] && { log "$CANDIDATE exists without candidate.json; needs a look"; exit 6; }
  log "build $CANDIDATE from the reading (CPU, TARGET $TARGET)"
  nice -n 15 "$PYCPU" -I -B "$SRC/scripts/r38_r7/b03/candidate_build.py" "$CANDIDATE" "$READING" "$CAPTURE" "$TARGET" \
    > "$ROOT/.r38-r7-b03-build-$$.json"
  rc=$?
  cat "$ROOT/.r38-r7-b03-build-$$.json"; rm -f "$ROOT/.r38-r7-b03-build-$$.json"
  if [ "$rc" -eq 3 ]; then log "the reading proposes no candidate; B03 and B04 end here"; exit 0; fi
  [ "$rc" -ne 0 ] && { log "candidate build failed rc=$rc; queue stops"; exit "$rc"; }
else
  log "$CANDIDATE already built; not repeated"
fi

resume "r38-r7-b03-native-v$VERSION" b03-native 170 9900 -- "$PY" -I -B "$WORKER" controller \
  --phase native --version "$VERSION" || exit $?
analyze b03-screen b03/candidate_analyze.py "r38-r7-b03-derived-v$VERSION" "$VERSION" "$PANEL" "$BASELINE" "$COMMIT" \
  || exit $?
rm -f "$ROOT"/.r38-r7-*-"$$.stderr"
log "b03 stage complete"
