#!/usr/bin/env bash
# R38-R7 A02 queue: the padded-runtime exact check, then the unchanged R6.1 qualification
# (seven configurations, four rows, 24 steps, tie epsilon 0.25) under the shared lease.
# Read-only for every model and checkpoint; no replay.
#
# Do not stop this unit while a controller is running: the lease wrapper is a child of this
# unit, and killing it leaves a lease without a release record (recovered only by the
# wrapper's stale_lease_recovered path at the next acquire).
# Usage: r7_a02_exact_queue.sh SOURCE_DIR COMMIT VERSION
set -u
SRC="$1"; COMMIT="$2"; VERSION="${3:-1}"
PY=/usr/bin/python3
ROOT=/home/cc/.cache/mt-pruning
WORKER="$SRC/scripts/r38_r7/a02/exact_worker.py"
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
run exact "${EXACT_MINUTES:-110}" "${EXACT_TIMEOUT:-6300}" -- \
  "$PY" -I -B "$WORKER" controller --version "$VERSION" --panel-version 1 \
  --start-batch r38-r5-b01-train-v8 --start-step 128 --grouped || exit $?
log "A02 exact check complete"
