#!/usr/bin/env bash
# Hand the GPU from the post stage to the B02 stage between two phases, without stopping a
# controller. The post queue (fullprefix-post) is running the native T0 batch; after a phase
# ends it waits one quiet minute before it starts the next controller. This unit waits for the
# T0 chain receipt to reach its final state, stops the post queue inside that minute, checks
# that nothing of R7 is running, then starts the B02 stage (training of F2, F3, F4, generation,
# analysis) and queues the post stage behind it. A finished batch is never repeated: the
# restarted post stage skips T0.
set -u
R=/home/cc/.cache/mt-pruning
M=/home/cc/mt-ops
SRC2=$R/r38-r7-source-fp-v2
SRC1=$R/r38-r7-source-fp-v1
C2=e012174a4b819ee510e76183ccc0c0619a00a859
C1=455f96271a37524b417698b843e40af7f2d401dd
Q=$M/r7_fullprefix_queue3.sh
receipt=$R/r38-r7-a03-native-t0-v3.chain_receipt.json
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
n=0
# The receipt is written as CONTROLLER_RESERVED when the controller starts and rewritten at the end.
until grep -q '"status": "CHAIN_TERMINAL"\|"status": "CHAIN_FAILED_NO_REPLAY"' "$receipt" 2>/dev/null; do
  sleep 3; n=$((n + 1))
  [ "$n" -lt 7200 ] || { log "T0 did not end within six hours; handoff abandoned, post keeps the GPU"; exit 4; }
done
log "T0 ended: $(grep -o '"status": "[A-Z_]*"' "$receipt")"
systemctl --user stop fullprefix-post.service
log "fullprefix-post stopped between phases"
sleep 5
if pgrep -af 'r38-r7-.*controller|v100_lease.sh run' | grep -v pgrep | grep -q .; then
  log "an R7 controller or lease is still running; the B02 stage is not started"
  pgrep -af 'controller|v100_lease.sh run' | grep -v pgrep | cut -c1-200
  exit 5
fi
systemctl --user reset-failed fullprefix-b02b.service fullprefix-post2.service 2>/dev/null
systemd-run --user --unit fullprefix-b02b --collect -p WorkingDirectory="$SRC2" \
  -p StandardOutput=append:$M/fullprefix-b02b.log -p StandardError=append:$M/fullprefix-b02b.log \
  /bin/bash "$Q" "$SRC2" "$C2" b02 3 1 3 || { log "B02 stage not started"; exit 6; }
log "B02 stage started (fullprefix-b02b)"
systemd-run --user --unit fullprefix-post2 --collect -p WorkingDirectory="$SRC1" \
  -p StandardOutput=append:$M/fullprefix-post2.log -p StandardError=append:$M/fullprefix-post2.log \
  /bin/bash "$Q" "$SRC1" "$C1" post 3 1 3 fullprefix-b02b.service || { log "post stage not queued"; exit 7; }
log "post stage queued behind the B02 stage (fullprefix-post2)"
