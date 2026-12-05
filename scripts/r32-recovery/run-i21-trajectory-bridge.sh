#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/i21-trajectory-bridge-v1; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; B=$R/r28-flex/build/bin
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 459e27fd772ddbdc193398ae01adb26c9abef0054a9a02307abaa12900cf4f41 "$D/i21-trajectory-bridge.py"
check ce52eb3a1877229f75218c5fc67c693a79cfab357944712d9224b34c8b166440 "$O/plan.json"
check 5c9cd3712a13e1926ecc69027c18667d7b6111c904a968adec4f94278003fea1 "$O/inputs.txt"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
"$E" -I -B - "$D" "$B" <<'PY'
import json,sys,pathlib,hashlib
d,b=map(pathlib.Path,sys.argv[1:])
for n,h in json.loads((d/"plan.json").read_text())["runtime_hashes"].items(): assert hashlib.sha256((b/n).read_bytes()).hexdigest()==h,n
PY
for a in fusion three teacher; do
 case "$a" in
 fusion) M=$D/anchor-fusion-v1/k64-q4mp.gguf; H=a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170; W=64;;
 three) M=$D/i19-three-layer-k64-v1/k64-q4mp.gguf; H=45bebc988d1918a99aa78d8ae9b9be50b52411d48c942673d648717e7f1f685e; W=64;;
 teacher) M=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf; H=5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619; W=128;;
 esac
 check "$H" "$M"
 rc=75
 for i in 1 2 3; do
  test ! -e "$O/$a"
  if bash "$V/lease-step.sh" "r32-i21-$a-$i" gpu 15 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/capture-wave" "$M" "$W" "$O/inputs.txt" "$O/$a" both >"$O/$a.log" 2>&1; then rc=0; break; else rc=$?; fi
  test "$rc" -eq 75 || exit "$rc"; sleep 30
 done
 test "$rc" -eq 0
done
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 "$E" -I -B "$D/i21-trajectory-bridge.py" analyze
