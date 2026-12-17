#!/usr/bin/env bash
# R38-R7: count the tokens each adapted expert is routed on (batch r38-r7-b02-routed-tokens-v1),
# after a waiting unit has ended. Waits for the GPU like the stage queues: defers while another
# project holds it and retries while the lease reports busy. A finished batch is never repeated.
#   routed_tokens_queue.sh SOURCE_DIR COMMIT PROFILE_VERSION [WAIT_UNIT]
set -u
SRC="$1"; COMMIT="$2"; PROFILE="$3"; WAIT_UNIT="${4:-}"
R=/home/cc/.cache/mt-pruning
M=/home/cc/mt-ops
PY=$R/r29-k64-qlora-feas-v1/venv/bin/python
BATCH=r38-r7-b02-routed-tokens-v1
WORKER=$SRC/scripts/r38_r7/b02/routed_tokens.py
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

[ -f "$R/r38-r7-b02-profile-v$PROFILE.chain_receipt.json" ] || { log "profile v$PROFILE missing; queue stops"; exit 3; }
if [ -e "$R/$BATCH" ] || [ -e "$R/$BATCH.chain_receipt.json" ]; then log "$BATCH exists; not repeated"; exit 0; fi
# the worker's command line with the worker's own parser, before any lease
"$PY" -I -B - "$WORKER" "$BATCH" "$COMMIT" "$PROFILE" <<'PY' || exit 4
import sys
sys.path[:0] = [sys.argv[1].rsplit('/', 1)[0]]
import common
common.admitted_worker_command(sys.argv[1], sys.argv[2], sys.argv[3],
                               ['--phase', 'routed-tokens', '--version', '1', '--dataset-version', '1',
                                '--profile-version', sys.argv[4], '--grouped'])
print('worker command admitted')
PY
quiet=0; attempt=0
while :; do
  if [ "$(foreign)" -gt 0 ]; then quiet=0; log "another project holds the GPU; waiting"; sleep 60; continue; fi
  quiet=$((quiet + 1))
  if [ "$quiet" -lt 2 ]; then sleep 60; continue; fi
  "$PY" -I -B "$WORKER" controller --source-commit "$COMMIT" --max-minutes 45 --timeout-s 2400 \
    --phase routed-tokens --version 1 --profile-version "$PROFILE" --grouped 2>"$M/.routed-tokens-$$.stderr"
  rc=$?
  quiet=0
  if [ "$rc" -eq 0 ]; then log "routed tokens: $BATCH terminal"; rm -f "$M/.routed-tokens-$$.stderr"; exit 0; fi
  if grep -q busy "$M/.routed-tokens-$$.stderr" && [ "$attempt" -lt 240 ]; then
    attempt=$((attempt + 1)); log "lease busy ($attempt)"; sleep 60; continue
  fi
  log "routed tokens: rc=$rc; queue stops"; cat "$M/.routed-tokens-$$.stderr"; exit "$rc"
done
