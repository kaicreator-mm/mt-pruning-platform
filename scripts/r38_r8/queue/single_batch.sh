#!/usr/bin/env bash
# R38-R8: one bounded GPU batch behind whatever holds the GPU (the R7 single_batch_queue.sh,
# with the paths of this round). Defers while another project holds the GPU and retries while
# the lease reports busy. A finished batch is never repeated. The worker's command line is
# checked with the worker's own parser before any lease (an argument defect must not consume
# a batch identity).
#
#   single_batch.sh SOURCE_DIR COMMIT WORKER_BATCH MAX_MINUTES TIMEOUT_S WAIT_UNIT -- CONTROLLER_ARGS...
#   WORKER is relative to scripts/r38_r8; WAIT_UNIT is a user unit to wait for, or ''.
# Run it as a transient user unit whose name avoids ^r[0-9]+- (r8_common.stage_unit).
set -u
SRC="$1"; COMMIT="$2"; REL="$3"; BATCH="$4"; MINUTES="$5"; TIMEOUT="$6"; WAIT_UNIT="${7:-}"
R=/home/cc/.cache/mt-pruning
M=/home/cc/mt-ops
PY=/usr/bin/python3
WORKER=$SRC/scripts/r38_r8/$REL
[ "${8:-}" = "--" ] && shift 8 || { echo "expected -- before the controller arguments" >&2; exit 2; }
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

foreign() {
  local apps workflows
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  workflows=$(pgrep -af 'xmodel_ext.workflow|df1[0-9]_arms' | grep -v pgrep | grep -c .)
  echo $((apps + workflows))
}

waited=0
while [ -n "$WAIT_UNIT" ] && systemctl --user is-active --quiet "$WAIT_UNIT" && [ "$waited" -lt 1500 ]; do
  sleep 60; waited=$((waited + 1))
done
[ -z "$WAIT_UNIT" ] || log "waited ${waited} minutes for $WAIT_UNIT"

if [ -e "$R/$BATCH" ] || [ -e "$R/$BATCH.chain_receipt.json" ]; then log "$BATCH exists; not repeated"; exit 0; fi
# the worker must accept exactly what the controller forwards and resolve the reserved batch
"$PY" -I -B - "$WORKER" "$BATCH" "$COMMIT" "$@" <<'PY' || exit 4
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parents[1]))   # scripts/r38_r8
import r8_common
r8_common.r7.admitted_worker_command(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
print('worker command admitted')
PY
quiet=0; attempt=0
while :; do
  if [ "$(foreign)" -gt 0 ]; then quiet=0; log "another project holds the GPU; waiting"; sleep 60; continue; fi
  quiet=$((quiet + 1))
  if [ "$quiet" -lt 2 ]; then sleep 60; continue; fi
  "$PY" -I -B "$WORKER" controller --source-commit "$COMMIT" --max-minutes "$MINUTES" --timeout-s "$TIMEOUT" \
    "$@" 2>"$M/.r8-single-batch-$$.stderr"
  rc=$?
  quiet=0
  if [ "$rc" -eq 0 ]; then log "$BATCH terminal"; rm -f "$M/.r8-single-batch-$$.stderr"; exit 0; fi
  if grep -q busy "$M/.r8-single-batch-$$.stderr" && [ "$attempt" -lt 240 ]; then
    attempt=$((attempt + 1)); log "lease busy ($attempt)"; sleep 60; continue
  fi
  log "$BATCH: rc=$rc; queue stops"; cat "$M/.r8-single-batch-$$.stderr"; exit "$rc"
done
