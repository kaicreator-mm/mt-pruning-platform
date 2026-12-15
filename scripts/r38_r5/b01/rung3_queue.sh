#!/usr/bin/env bash
# R38-R5 B01 rung 3 (256 steps), run as the repeat arm of the R38-R6 stage machinery.
#
# Waits for the wider real-model check of the grouped expert path (moecheck-v4, eight rows),
# then makes 128 more updates from the verified 128-step checkpoint and generates for each
# of the four checkpoints (160, 192, 224, 256).
#
# Training uses the grouped path only if that check reports bitwise equality. An update takes
# about 73 s with the pinned forward, more than one lease holds for 128 updates, so the pinned
# run is two segments (129-192, then 193-256 from the verified checkpoint); its checkpoints
# 224 and 256 then live in the second segment's batch (version 2).
#
# Usage: rung3_queue.sh SOURCE_DIR SOURCE_COMMIT
set -u
SRC="$1"; COMMIT="$2"
ROOT=/home/cc/.cache/mt-pruning
CHECK=$ROOT/r38-r5-b01-moecheck-v4.chain_receipt.json
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

unit=$(sed -E 's#.*/([^/]+)\.service$#\1#' /proc/self/cgroup | tail -1)
if [[ "$unit" =~ ^r[0-9]+- ]]; then
  log "unit '$unit' matches the lease's MT pattern; run this under another unit name"
  exit 2
fi

log "waiting for $CHECK"
while ! grep -qE 'CHAIN_TERMINAL|CHAIN_FAILED_NO_REPLAY' "$CHECK" 2>/dev/null; do sleep 15; done
if ! grep -q CHAIN_TERMINAL "$CHECK"; then
  log "the grouped-path check did not end cleanly; rung 3 is not started from an unknown path"
  exit 3
fi
sleep 20  # let the lease release settle
status=$(/usr/bin/python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" \
         "$ROOT/r38-r5-b01-moecheck-v4/moecheck.json" 2>/dev/null)
final=1
jobs=()
if [ "$status" = GROUPED_MOE_BITWISE_EQUAL_TO_PINNED ]; then
  log "grouped expert path is bitwise equal on eight rows: training uses it, one segment"
  jobs+=("train|170|9900|--arm repeat --version 1 --grouped")
else
  log "grouped expert path not usable ('$status'): pinned forward, two segments"
  jobs+=("train|170|9900|--arm repeat --version 1 --stop-after 64")
  jobs+=("train|170|9900|--arm repeat --version 2 --resume-from r38-r5-b01-rung3-v1 --resume-step 192")
  final=2
fi
for step in 256 192 224 160; do
  version=1
  [ "$final" = 2 ] && [ "$step" -ge 224 ] && version=2   # written by the second segment
  jobs+=("generate|45|2700|--arm repeat --version $version --step $step")
done
# PREP=0: no stage panel is read for the repeat arm (it trains on the R5 panel).
exec /usr/bin/env PREP=0 PANEL_VERSION=1 /usr/bin/bash "$SRC/scripts/r38_r6/b01/queue.sh" \
     "$SRC" "$COMMIT" r38-r5-b01-train-v8 "" -- "${jobs[@]}"
