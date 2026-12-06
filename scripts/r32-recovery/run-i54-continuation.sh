#!/bin/bash
# Bounded dependency on an already-running I54 ordinary training unit.
# No GPU lease held here; never start export unless both actual units succeed.
set -euo pipefail
export XDG_RUNTIME_DIR=/run/user/$(id -u)
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; W=$D/i54-functional-composition-v1; E=$HOME/miniconda3/envs/mt-pruning/bin/python
test "$(git hash-object "$D/run-i54-export-eval.sh")" = 0907403d8fc9aaac99439ffc38c9954e04843883
test "$(git hash-object "$D/i54_paired_analysis.py")" = 1be26ac680faa1093a7c7926716ddb84757f747e
test -s "$W/precision/result.json"
test "$(systemctl --user show r32-i54-train-precision.service -p Result --value)" = success
deadline=$((SECONDS+1500))
while :; do
 state=$(systemctl --user show r32-i54-train-ordinary.service -p ActiveState --value)
 case "$state" in
 active|activating|deactivating) test "$SECONDS" -lt "$deadline"; sleep 5;;
 inactive) test "$(systemctl --user show r32-i54-train-ordinary.service -p Result --value)" = success; test -s "$W/ordinary/result.json"; break;;
 *) echo "ordinary not successful: $state" >&2; exit 1;;
 esac
done
bash "$D/run-i54-export-eval.sh"
bash "$V/lease-step.sh" r32-i54-paired-readback cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -I -B "$D/i54_paired_analysis.py" readback
sha256sum "$W/paired-result.json"
