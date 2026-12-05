#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/i12-expert-swap-v1; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; B=$R/r28-flex/build/bin; M=$D/anchor-fusion-v1/k64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 79ca1ae852ba30cfcd74e9723d3aace60ffb1c178df1844032fba8ccc364193c "$O/plan.json"
check 7120613a453ca69a05a952631732fb5c937cf1c8470e2220407857a6dad48bea "$O/expert.bin"
check 4da371e22515cf33eed9589160ce047287f3cf64a46bdc5c43237176d064f68a "$O/inputs.txt"
check 9e6b3ed8ed3027037120a73aa9468abd9980d7f2d6e6de838c81eaa2f9db5c82 "$D/i12-expert-swap.py"
check 8c30bfd7e16f5b4389e5ada929c63a4fd1eff2effc35f9deee31ac3d72812759 "$D/i12-expert-swap"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
"$E" -I -B - "$D" "$B" <<'PY'
import json,sys,pathlib,hashlib
d,b=map(pathlib.Path,sys.argv[1:])
for n,h in json.loads((d/"plan.json").read_text())["runtime_hashes"].items(): assert hashlib.sha256((b/n).read_bytes()).hexdigest()==h,n
PY
rc=75
for i in 1 2 3; do
 test ! -e "$O/raw"
 if bash "$V/lease-step.sh" "r32-i12-swap-$i" gpu 10 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/i12-expert-swap" "$M" "$O/expert.bin" "$O/inputs.txt" "$O/raw" "$B/libllama.so"; then rc=0; break; else rc=$?; fi
 test "$rc" -eq 75 || exit "$rc"; sleep 30
done
test "$rc" -eq 0
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 "$E" -I -B "$D/i12-expert-swap.py" analyze
