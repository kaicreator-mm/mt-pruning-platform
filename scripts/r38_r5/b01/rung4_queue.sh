#!/usr/bin/env bash
# R38-R5 B01 rung 4 (256 to 512 steps). Arm it only when the gate fixed in the R5 README is
# open: a rung-3 checkpoint is a positive candidate that loses nothing against B01@128.
#
# Two segments of 128 updates from the verified 256-step checkpoint of rung 3 (each fits one
# lease; they compose into the uninterrupted run), then generation for each of the four
# checkpoints. The checkpoints 320 and 384 live in the first segment's batch, 448 and 512
# in the second's. The grouped expert path is used for training (moecheck-v4).
#
# Usage: rung4_queue.sh SOURCE_DIR SOURCE_COMMIT [RUNG3_BATCH] [WAIT_FOR_RECEIPT_OR_EMPTY]
set -u
SRC="$1"; COMMIT="$2"; RUNG3="${3:-r38-r5-b01-rung3-v1}"; WAIT="${4:-}"

unit=$(sed -E 's#.*/([^/]+)\.service$#\1#' /proc/self/cgroup | tail -1)
if [[ "$unit" =~ ^r[0-9]+- ]]; then
  printf '%s unit %s matches the lease pattern; run this under another unit name\n' "$(date -u +%FT%TZ)" "$unit"
  exit 2
fi

# PREP=0: the repeat arm trains on the R5 panel and reads no stage panel.
exec /usr/bin/env PREP=0 PANEL_VERSION=1 /usr/bin/bash "$SRC/scripts/r38_r6/b01/queue.sh" \
     "$SRC" "$COMMIT" "$RUNG3" "$WAIT" -- \
     "train|170|9900|--arm repeat --version 1 --r5-step 256 --grouped --stop-after 128" \
     "train|170|9900|--arm repeat --version 2 --r5-step 256 --grouped --resume-from r38-r5-b01-rung4-v1 --resume-step 384" \
     "generate|45|2700|--arm repeat --version 2 --r5-step 256 --step 512" \
     "generate|45|2700|--arm repeat --version 2 --r5-step 256 --step 448" \
     "generate|45|2700|--arm repeat --version 1 --r5-step 256 --step 384" \
     "generate|45|2700|--arm repeat --version 1 --r5-step 256 --step 320"
