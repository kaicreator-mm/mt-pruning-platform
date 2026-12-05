#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; P=$R/r29-k64-qlora-feas-v1/venv/bin/python
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 698e833d2a714c1c9d8278cb65f8c7ca48c425bb799647bc18a1bc39b49a79bf "$D/i10-retention-kl.py"
check 12a01dbd510e29675308338f4bd7cb31103f599e8f24775251486b0b1325aa97 "$D/i10-retention-bridge.py"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
"$P" -I -B "$D/i10-retention-kl.py"
rc=75
for i in 1 2 3; do
 test ! -e "$D/i10-retention-bridge-v1"
 if bash "$V/lease-step.sh" r32-i10-retention-bridge-v1 gpu 20 --hold-akg-lock -- "$P" -I -B "$D/i10-retention-bridge.py"; then rc=0; break; else rc=$?; fi
 test "$rc" -eq 75 || exit "$rc"; sleep 30
done
test "$rc" -eq 0
test -s "$D/i10-retention-bridge-v1/result.json"
sha256sum "$D/i10-retention-bridge-v1/result.json"
