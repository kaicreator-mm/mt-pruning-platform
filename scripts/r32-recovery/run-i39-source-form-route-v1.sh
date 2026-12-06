#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
O=$D/i39-source-form-route-v1
V=$R/r30-k64-distill-v2
E=$HOME/miniconda3/envs/mt-pruning/bin/python
B=$R/r28-flex/build/bin
p=$D/i39-source-form-route-v1.py
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$p")" = 3ae6bdda857e9e512724006c8a9625d092b881ee
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check a011fedf8d08d01786d6c4a0b99db993788c3f8b826c21569dbf6d9afd18e9f6 "$D/plan.json"
test ! -e "$O"
"$E" -I -B - "$D" "$B" <<'PY'
import pathlib,json,sys,hashlib,shutil
d,b=map(pathlib.Path,sys.argv[1:])
assert all(hashlib.sha256((b/n).read_bytes()).hexdigest()==h for n,h in json.load(open(d/"plan.json"))["runtime_hashes"].items())
assert shutil.disk_usage(d).free>=40*2**30
PY
bash "$V/lease-step.sh" r32-i39-prepare cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -I -B "$p" prepare
sha256sum "$O/plan.json" "$O/inputs.txt"
for a in teacher fusion; do
 case "$a" in
 teacher) M=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf; H=5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619; W=128;;
 fusion) M=$D/anchor-fusion-v1/k64-q4mp.gguf; H=a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170; W=64;;
 esac
 check "$H" "$M"
 for mode in off on; do
  test ! -e "$O/$a-$mode"
  bash "$V/lease-step.sh" "r32-i39-$a-$mode" gpu 15 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/capture-wave" "$M" "$W" "$O/inputs.txt" "$O/$a-$mode" "$mode"
 done
done
bash "$V/lease-step.sh" r32-i39-analyze cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$E" -I -B "$p" analyze
sha256sum "$O/result.json"
bash "$R/r29-depth-study-v1/lease-json-fixed-v2.sh" status
