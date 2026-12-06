#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
O=$D/i41-l30-e5-swap-v1
V=$R/r30-k64-distill-v2
E=$HOME/miniconda3/envs/mt-pruning/bin/python
B=$R/r28-flex/build/bin
L=$R/r28-flex/llama.cpp
M=$D/anchor-fusion-v1/k64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$D/i41-l30-e5-swap.cpp")" = 4d45117e9ab8136b908b822612d03d2238eb5a1b
test "$(git hash-object "$D/i41-l30-e5-swap.py")" = 4cf0be3b5d2f2dafd973f436b56c0d9e66324add
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check a011fedf8d08d01786d6c4a0b99db993788c3f8b826c21569dbf6d9afd18e9f6 "$D/plan.json"
test ! -e "$O"; test ! -e "$D/i41-l30-e5-swap"
"$E" -I -B - "$D" "$B" <<'PY'
import pathlib,json,sys,hashlib,shutil
d,b=map(pathlib.Path,sys.argv[1:])
assert all(hashlib.sha256((b/n).read_bytes()).hexdigest()==h for n,h in json.load(open(d/"plan.json"))["runtime_hashes"].items())
assert shutil.disk_usage(d).free>=40*2**30
PY
bash "$V/lease-step.sh" r32-i41-compile cpu 15 -- /usr/bin/g++ -std=c++17 -O2 -I"$L/include" -I"$L/ggml/include" "$D/i41-l30-e5-swap.cpp" -L"$B" -Wl,-rpath,"$B" -lllama -lggml -lggml-base -ldl -o "$D/i41-l30-e5-swap"
sha256sum "$D/i41-l30-e5-swap"
bash "$V/lease-step.sh" r32-i41-prepare cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$D/i41-l30-e5-swap.py" prepare
sha256sum "$O/plan.json" "$O/expert.bin" "$O/inputs.txt"
check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
"$E" -I -B - "$O" "$D" <<'PY'
import pathlib,json,sys,hashlib
o,d=map(pathlib.Path,sys.argv[1:]);p=json.load(open(o/"plan.json"))
for f,h in ((o/"inputs.txt",p["inputs_sha256"]),(o/"expert.bin",p["expert_sha256"]),(d/"i41-l30-e5-swap",p["binary_sha256"])):
 assert hashlib.sha256(f.read_bytes()).hexdigest()==h
PY
bash "$V/lease-step.sh" r32-i41-runtime-swap gpu 15 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/i41-l30-e5-swap" "$M" "$O/expert.bin" "$O/inputs.txt" "$O/raw" "$B/libllama.so"
bash "$V/lease-step.sh" r32-i41-analyze cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$E" -I -B "$D/i41-l30-e5-swap.py" analyze
sha256sum "$O/result.json"
bash "$R/r29-depth-study-v1/lease-json-fixed-v2.sh" status
