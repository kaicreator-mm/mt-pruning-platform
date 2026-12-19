#!/usr/bin/env bash
# R39-D01: the three dense arms of one phase in a fixed order, each through queue.sh. The chain
# stops at the first batch that does not end as its queue expects; a terminal batch is never
# repeated, so the chain can be started again after an interruption.
#
#   chain.sh SOURCE_DIR COMMIT PHASE VERSION [WAIT_UNIT]
# PHASE is smoke or native; VERSION is the frozen prompt version; WAIT_UNIT is a user unit the
# first batch waits for, or ''.
# Run it as a transient user unit whose name avoids ^r[0-9]+- (v100_lease.sh reads such a name
# as a running wave and refuses every batch).
set -u
SRC="$1"; COMMIT="$2"; PHASE="$3"; VERSION="$4"; WAIT_UNIT="${5:-}"
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
for ARM in D7Q8 D7Q4 D18Q8; do
  log "$PHASE $ARM v$VERSION: the queue starts"
  bash "$SRC/scripts/r39_dense/queue.sh" "$SRC" "$COMMIT" "$PHASE" "$ARM" "$VERSION" "$WAIT_UNIT"
  rc=$?
  [ "$rc" -eq 0 ] || { log "$PHASE $ARM ended with rc=$rc; the chain stops here"; exit "$rc"; }
done
log "$PHASE v$VERSION: the three arms are terminal"
