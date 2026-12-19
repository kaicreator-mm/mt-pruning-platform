#!/usr/bin/env bash
# R38-R8 L01: the generation step as a chain of no-replay batches in the registered order
# (screen_worker.PLAN): the smoke, then every pass in two shards of 32 rows. A terminal batch
# is never repeated, so the chain can be started again after an interruption; it stops at the
# first batch that does not end as the queue expects.
#
#   screen_queue.sh SOURCE_DIR COMMIT
# VERSIONS="PHASE:MODULE:SHARD=VERSION ..." gives one shard a later identity after an attempt
# that was cut before its chain ended; the reading takes the same overrides as --shard.
# Run it as a transient user unit whose name avoids ^r[0-9]+- (r8_common.stage_unit).
set -u
SRC="$1"; COMMIT="$2"
VERSIONS="${VERSIONS:-}"
R=/home/cc/.cache/mt-pruning
M=/home/cc/mt-ops
PY=/usr/bin/python3
REL=l01/screen_worker.py
WORKER=$SRC/scripts/r38_r8/$REL
QUEUE=$SRC/scripts/r38_r8/queue/single_batch.sh
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

# PHASE MODULE SHARD -> "BATCH MINUTES TIMEOUT": the identity and the lease the worker names
describe() {
  "$PY" -I -B - "$WORKER" "$@" "$VERSIONS" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))   # scripts/r38_r8/l01
import screen_reading
overrides = {}
for item in sys.argv[5].split():
    key, _, version = item.rpartition('=')
    overrides[key] = int(version)
phase = sys.argv[2]
print(screen_reading.shard_name(phase, sys.argv[3], int(sys.argv[4]), 1, overrides),
      *screen_reading.screen.LEASES[phase])
PY
}

terminal() {
  [ -e "$R/$1.chain_receipt.json" ] && "$PY" -I -B -c '
import json, sys
sys.exit(0 if json.load(open(sys.argv[1])).get("status") == "CHAIN_TERMINAL" else 1)' "$R/$1.chain_receipt.json"
}

one() {  # PHASE MODULE SHARD: one batch behind whatever holds the GPU
  local described batch minutes timeout rc
  described=$(describe "$@") || { log "no identity for $*"; exit 4; }
  read -r batch minutes timeout <<<"$described"
  if terminal "$batch"; then log "$batch is terminal; not repeated"; return 0; fi
  bash "$QUEUE" "$SRC" "$COMMIT" "$REL" "$batch" "$minutes" "$timeout" '' -- \
    --phase "$1" --version "${batch##*-v}" --module "$2" --shard "$3" --grouped
  rc=$?
  [ "$rc" -eq 0 ] || { log "$batch ended with rc=$rc; the chain stops here"; exit "$rc"; }
}

one smoke L5-trainable 0
while read -r phase module shards; do
  for ((k = 0; k < shards; k++)); do one "$phase" "$module" "$k"; done
done < <("$PY" -I -B - "$WORKER" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))
import screen_worker
for phase, module in screen_worker.PLAN:
    print(phase, module, screen_worker.SHARDS)
PY
)
log "every pass of the generation step of L01 has been run"
