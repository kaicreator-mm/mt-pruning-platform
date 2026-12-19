#!/usr/bin/env bash
# R39-D01: one bounded GPU batch behind whatever holds the GPU and behind the R38-R8 screen queue
# (the R7/R8 single_batch.sh, with the worker and the batch names of this comparison). Defers
# while another wave or project holds the GPU and retries while the lease reports busy. A
# finished batch is never repeated. The worker's command line is checked with the worker's own
# parser before any lease (an argument defect must not consume a batch identity).
#
#   queue.sh SOURCE_DIR COMMIT PHASE ARM VERSION [WAIT_UNIT]
# PHASE is smoke or native; WAIT_UNIT is a user unit to wait for before anything else (the R8
# screen queue), or ''. Run it as a transient user unit whose name avoids ^r[0-9]+-
# (v100_lease.sh reads such a name as a running wave and refuses every batch).
set -u
SRC="$1"; COMMIT="$2"; PHASE="$3"; ARM="$4"; VERSION="$5"; WAIT_UNIT="${6:-}"
R=/home/cc/.cache/mt-pruning
M=/home/cc/mt-ops/r39-d01
PY=/usr/bin/python3
WORKER=$SRC/scripts/r39_dense/native_worker.py
case "$PHASE" in
  smoke) MINUTES=30; TIMEOUT=1500;;
  native) MINUTES=150; TIMEOUT=8400;;
  *) echo "unknown phase $PHASE" >&2; exit 2;;
esac
BATCH="r39-d01-$PHASE-$(printf '%s' "$ARM" | tr 'A-Z' 'a-z')-v$VERSION"
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
foreign() {
  local apps workflows
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  workflows=$(pgrep -af 'xmodel_ext.workflow|df1[0-9]_arms' | grep -v pgrep | grep -c .)
  echo $((apps + workflows))
}

waited=0
while [ -n "$WAIT_UNIT" ] && systemctl --user is-active --quiet "$WAIT_UNIT" && [ "$waited" -lt 420 ]; do
  sleep 60; waited=$((waited + 1))
done
[ -z "$WAIT_UNIT" ] || log "waited ${waited} minutes for $WAIT_UNIT"

if [ -e "$R/$BATCH" ] || [ -e "$R/$BATCH.chain_receipt.json" ]; then log "$BATCH exists; not repeated"; exit 0; fi
# the worker must accept exactly what the controller forwards and resolve the reserved batch;
# importing the worker first puts scripts/r38_r8 and the rest on the path
"$PY" -I -B - "$WORKER" "$BATCH" "$COMMIT" "$PHASE" "$ARM" "$VERSION" <<'PY' || exit 4
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))       # scripts/r39_dense
import native_worker                                  # noqa: E402
import r8_common                                      # noqa: E402
r8_common.r7.admitted_worker_command(sys.argv[1], sys.argv[2], sys.argv[3], [
    '--phase', sys.argv[4], '--arm', sys.argv[5], '--version', sys.argv[6],
    '--request-timeout', '900', '--startup-seconds', '900'])
print('worker command admitted')
PY

# the inputs are checked outside any lease, exactly as the worker checks them inside one: an
# incomplete download must not consume a batch identity. CPU and disk only.
checked=0
until "$PY" -I -B - "$WORKER" "$ARM" "$VERSION" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))       # scripts/r39_dense
import native_worker                                  # noqa: E402
native_worker.verify_inputs(sys.argv[2], int(sys.argv[3]))
print('inputs verified', file=sys.stderr)
PY
do
  checked=$((checked + 1))
  if [ "$checked" -ge 120 ]; then log "$ARM: its inputs are still not what the plan names; the queue stops"; exit 4; fi
  log "$ARM: inputs not ready (attempt $checked); waiting a minute"; sleep 60
done

quiet=0; attempt=0
while :; do
  if [ "$(foreign)" -gt 0 ]; then quiet=0; log "another process holds the GPU; waiting"; sleep 60; continue; fi
  quiet=$((quiet + 1))
  if [ "$quiet" -lt 2 ]; then sleep 60; continue; fi
  "$PY" -I -B "$WORKER" controller --source-commit "$COMMIT" --phase "$PHASE" --arm "$ARM" --version "$VERSION" \
    --max-minutes "$MINUTES" --timeout-s "$TIMEOUT" 2>"$M/.r39-dense-$$.stderr"
  rc=$?
  quiet=0
  if [ "$rc" -eq 0 ]; then log "$BATCH terminal"; rm -f "$M/.r39-dense-$$.stderr"; exit 0; fi
  if grep -q busy "$M/.r39-dense-$$.stderr" && [ "$attempt" -lt 240 ]; then
    attempt=$((attempt + 1)); log "lease busy ($attempt)"; sleep 60; continue
  fi
  log "$BATCH: rc=$rc; queue stops"; cat "$M/.r39-dense-$$.stderr"; exit "$rc"
done
