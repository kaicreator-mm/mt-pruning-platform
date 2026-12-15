#!/usr/bin/env bash
# R38-R5 B01 sequential controller queue (resource-aware, no replay).
#
# Every job is one no-replay controller run. The queue waits for a predecessor chain
# receipt, retries a job only while the GPU or the shared locks are busy (no claim is
# written in that case), and stops at the first failed chain.
#
# Usage: queue.sh SOURCE_DIR SOURCE_COMMIT WAIT_FOR_RECEIPT_OR_EMPTY -- \
#          "phase|minutes|timeout_s|extra arguments" ...
set -u
SRC="$1"; COMMIT="$2"; WAIT="$3"
shift 3
[ "${1:-}" = "--" ] || { echo "expected -- before jobs" >&2; exit 2; }
shift
PY=/usr/bin/python3
WORKER="$SRC/scripts/r38_r5/b01/b01_worker.py"
ROOT=/home/cc/.cache/mt-pruning

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

# The shared lease counts every active unit named rNN-... as running MT work and refuses
# new batches while one is active: a queue or waiter must never run under such a name.
unit=$(sed -E 's#.*/([^/]+)\.service$#\1#' /proc/self/cgroup | tail -1)
if [[ "$unit" =~ ^r[0-9]+- ]]; then
  log "unit '$unit' matches the lease's MT pattern; run this under another unit name"
  exit 2
fi

usable_cache() {
  local status
  status=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" \
           "$ROOT/${KVCHECK:-r38-r5-b01-kvcheck-v4}/kvcheck.json" 2>/dev/null)
  case "$status" in
    KV_CACHE_TOKEN_IDENTICAL_ON_PANEL|KV_CACHE_DIVERGES_ONLY_AT_TOP2_TIES) return 0 ;;
    *) log "kvcheck status '$status' is not usable; queue stops before cached generation"; return 1 ;;
  esac
}

if [ -n "$WAIT" ]; then
  log "waiting for $WAIT"
  while ! grep -qE 'CHAIN_TERMINAL|CHAIN_FAILED_NO_REPLAY' "$WAIT" 2>/dev/null; do sleep 30; done
  if ! grep -q CHAIN_TERMINAL "$WAIT"; then
    log "predecessor chain failed; queue stops"
    exit 3
  fi
  sleep 20  # let the lease release settle
fi

for job in "$@"; do
  IFS='|' read -r phase minutes timeout extra <<<"$job"
  attempt=0
  while :; do
    log "start $phase ($extra)"
    # shellcheck disable=SC2086
    "$PY" -I -B "$WORKER" controller --phase "$phase" --source-commit "$COMMIT" \
        --max-minutes "$minutes" --timeout-s "$timeout" $extra 2>"$ROOT/.b01-queue-$phase.stderr"
    rc=$?
    if [ "$rc" -eq 0 ]; then
      break
    fi
    if grep -q "busy" "$ROOT/.b01-queue-$phase.stderr" && [ "$attempt" -lt 120 ]; then
      attempt=$((attempt + 1))
      log "$phase deferred: GPU or shared locks busy (retry $attempt)"
      sleep 60
      continue
    fi
    log "end $phase rc=$rc; queue stops"
    cat "$ROOT/.b01-queue-$phase.stderr" >&2
    exit "$rc"
  done
  log "end $phase"
  if [ "$phase" = "kvcheck" ]; then
    usable_cache || exit 5
  fi
done
log "queue complete"
