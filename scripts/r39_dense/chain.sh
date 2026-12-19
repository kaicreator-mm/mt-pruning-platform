#!/usr/bin/env bash
# R39-D01: the three dense arms of one phase in a fixed order, each through queue.sh. The chain
# stops at the first batch that does not end as its queue expects; a terminal batch is never
# repeated, so the chain can be started again after an interruption.
#
#   chain.sh SOURCE_DIR COMMIT PHASE [WAIT_UNIT]
# PHASE is smoke or native; WAIT_UNIT is a user unit the first batch waits for, or ''.
# Run it as a transient user unit whose name avoids ^r[0-9]+- (v100_lease.sh reads such a name
# as a running wave and refuses every batch).
set -u
SRC="$1"; COMMIT="$2"; PHASE="$3"; WAIT_UNIT="${4:-}"
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
for ARM in D7Q8 D7Q4 D18Q8; do
  log "$PHASE $ARM: the queue starts"
  bash "$SRC/scripts/r39_dense/queue.sh" "$SRC" "$COMMIT" "$PHASE" "$ARM" 1 "$WAIT_UNIT"
  rc=$?
  [ "$rc" -eq 0 ] || { log "$PHASE $ARM ended with rc=$rc; the chain stops here"; exit "$rc"; }
done
log "$PHASE: the three arms are terminal"
