#!/usr/bin/env bash
# R38-R7 N01/N02 queue: full-prefix generation of all memory arms in three lease parts
# (a: N0,N1; b: N2,N3; c: S2,S3,S4 with exact-OFF reuse of N1), then the R6.1 mechanical
# analysis on the 32 screening rows. Resource-aware, no replay, one frozen start.
#
# Do not stop this unit while a controller is running: the lease wrapper is a child of this
# unit, and killing it leaves a lease without a release record (recovered only by the
# wrapper's stale_lease_recovered path at the next acquire).
# Usage: r7_n01n02_queue.sh SOURCE_DIR COMMIT VERSION
set -u
SRC="$1"; COMMIT="$2"; VERSION="${3:-1}"
PY=/usr/bin/python3
PYCPU=/home/cc/venvs/mt-pruning-cuda/bin/python
ROOT=/home/cc/.cache/mt-pruning
WORKER="$SRC/scripts/r38_r7/n01/full_prefix_worker.py"
ANALYSIS="$SRC/scripts/r38_r7/n01/analyze_full_prefix.py"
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
python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["status"] == "GROUPED_MOE_BITWISE_EQUAL_TO_PINNED"' \
  "$ROOT/r38-r6-1-moecheck-v3/moecheck.json" || exit 6
# Torch-free preflight: the panel opens, the screening row set and the N02 gates are as registered.
python3 -I -B -c '
import sys; sys.path[:0] = sys.argv[1:3]
import memory_worker as mw, full_prefix_worker as w
panel, report = mw.load_panel(1)
rows = w.screened_rows(panel)
assert len(rows) == 32, len(rows)
assert sorted(w.PARTS) == ["a", "b", "c"]
print("screening rows", len(rows), "panel", report["panel_sha256"][:16])
' "$SRC/scripts/r38_r7/n01" "$SRC/scripts/r38_r6_1" || exit 5
for part in a b c; do
  run "n01n02-$part" "${PART_MINUTES:-175}" "${PART_TIMEOUT:-10200}" -- \
    "$PY" -I -B "$WORKER" controller --part "$part" --version "$VERSION" --panel-version 1 \
    --start-batch r38-r5-b01-train-v8 --start-step 128 \
    --reuse-batch "r38-r7-n01n02-fullprefix-a-v$VERSION" --grouped || exit $?
done
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice -n 15 "$PYCPU" -I -B "$ANALYSIS" \
  "r38-r7-n01n02-fullprefix-derived-v$VERSION" "$VERSION" 1 "$COMMIT" \
  > "$ROOT/.r38-r7-n01n02-analysis-$$.json" || {
  cat "$ROOT/.r38-r7-n01n02-analysis-$$.json"; log "analysis failed; queue stops"; exit 7; }
tail -c 6000 "$ROOT/.r38-r7-n01n02-analysis-$$.json"
rm -f "$ROOT/.r38-r7-n01n02-analysis-$$.json" "$ROOT"/.r38-r7-n01n02-*-"$$".stderr
log "N01/N02 full-prefix queue complete"
