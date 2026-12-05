#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/i11-task-route-v1; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633 "$D/i11-task-route.py"
check 98b55a2337b5dc39d1c27f408235760196e4e84634abb989f48418172c1867a2 "$O/plan.json"
check c878880f8c3f4202b9e3540f903dbe36a164a6489927fde05a7b3aea558d41b4 "$O/inputs.txt"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
for arm in teacher AF; do
 case "$arm" in
 teacher) M=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf; H=5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619; W=128;;
 AF) M=$D/anchor-fusion-v1/k64-q4mp.gguf; H=a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170; W=64;;
 esac
 check "$H" "$M"
 rc=75
 for attempt in 1 2 3; do
  test ! -e "$O/$arm"
  if bash "$V/lease-step.sh" "r32-i11-route-$arm-$attempt" gpu 10 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/capture-wave" "$M" "$W" "$O/inputs.txt" "$O/$arm" on >>"$O/$arm.log" 2>&1; then rc=0; break; else rc=$?; fi
  test "$rc" -eq 75 || exit "$rc"; sleep 30
 done
 test "$rc" -eq 0
done
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 "$E" -I -B "$D/i11-task-route.py" analyze
