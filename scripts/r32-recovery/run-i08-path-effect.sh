#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
V=$R/r30-k64-distill-v2
P=$HOME/miniconda3/envs/mt-pruning/bin/python
O=$D/i08-path-effect-v1
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 23ee90433c4fefcc9685e56c99dc182248477c3e507c5bc0d75e153aabcc587d "$D/i08-path-effect.py"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
test ! -e "$O"
test "$(df -Pk "$D" | awk 'NR==2{print $4}')" -ge 2097152
"$P" -I -B "$D/i08-path-effect.py" prepare
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
for arm in ce contrast; do
  M=$D/i05-$arm-v2/k64-q4mp.gguf
  rc=75
  for i in 1 2 3; do
    test ! -e "$O/$arm"
    if bash "$V/lease-step.sh" "r32-i08-path-$arm-$i" gpu 15 --hold-akg-lock -- "$D/capture-wave" "$M" 64 "$D/i03-task-path-v1/inputs.txt" "$O/$arm" off >>"$O/$arm.log" 2>&1; then rc=0; break; else rc=$?; fi
    test "$rc" -eq 75 || exit "$rc"; sleep 30
  done
  test "$rc" -eq 0
done
"$P" -I -B "$D/i08-path-effect.py" analyze
