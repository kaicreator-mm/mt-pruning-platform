#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/i48-selective-direction-v1; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; B=$R/r28-flex/build/bin; L=$R/r28-flex/llama.cpp
M=$D/anchor-fusion-v1/k64-q4mp.gguf; BIN=$D/i48-l41-selective-direction; P=$D/i48-selective-direction-v1.py
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$BIN.cpp")" = 95dad74489a781e77975f7641e57079b6a6d5c24
test "$(git hash-object "$P")" = a5e483b1bf255ffe793f8d3db7fe90747774194f
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check a011fedf8d08d01786d6c4a0b99db993788c3f8b826c21569dbf6d9afd18e9f6 "$D/plan.json"
test ! -e "$O"; test ! -e "$BIN"
"$E" -I -B - "$D" "$B" <<'PY'
import pathlib,json,sys,hashlib,shutil
d,b=map(pathlib.Path,sys.argv[1:])
assert all(hashlib.sha256((b/n).read_bytes()).hexdigest()==h for n,h in json.load(open(d/"plan.json"))["runtime_hashes"].items())
assert shutil.disk_usage(d).free>=40*2**30
PY
cpu(){ local unit=$1;shift; bash "$V/lease-step.sh" "$unit" cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$P" "$@"; }
bash "$V/lease-step.sh" r32-i48-compile cpu 15 -- /usr/bin/g++ -std=c++17 -O2 -I"$L/include" -I"$L/ggml/include" "$BIN.cpp" -L"$B" -Wl,-rpath,"$B" -lllama -lggml -lggml-base -ldl -o "$BIN"
cpu r32-i48-prepare prepare
sha256sum "$BIN" "$O/plan.json" "$O/inputs.txt" "$O/vectors.bin" > "$O/prepare.sha256"
cat "$O/prepare.sha256"
check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
sha256sum -c "$O/prepare.sha256"
bash "$V/lease-step.sh" r32-i48-runtime gpu 15 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$BIN" "$M" "$O/vectors.bin" "$O/inputs.txt" "$O/raw" "$B/libllama.so"
sha256sum -c "$O/prepare.sha256"
cpu r32-i48-analyze analyze
sha256sum "$O/result.json"
bash "$R/r29-depth-study-v1/lease-json-fixed-v2.sh" status
