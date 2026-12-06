#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/i47-l41-transfer-v1; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; B=$R/r28-flex/build/bin; L=$R/r28-flex/llama.cpp
M=$D/anchor-fusion-v1/k64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$D/i47-l41-reciprocal-transfer.cpp")" = 24da83dcd983597bcce9ac2b6814b57e06abbc15
test "$(git hash-object "$D/i47-l41-transfer-v1.py")" = 9987b8734d9c2d99fd21bdb842b55763dac49620
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check a011fedf8d08d01786d6c4a0b99db993788c3f8b826c21569dbf6d9afd18e9f6 "$D/plan.json"
test ! -e "$O"; test ! -e "$D/i47-l41-reciprocal-transfer"
"$E" -I -B - "$D" "$B" <<'PY'
import pathlib,json,sys,hashlib,shutil
d,b=map(pathlib.Path,sys.argv[1:])
assert all(hashlib.sha256((b/n).read_bytes()).hexdigest()==h for n,h in json.load(open(d/"plan.json"))["runtime_hashes"].items())
assert shutil.disk_usage(d).free>=40*2**30
PY
bash "$V/lease-step.sh" r32-i47-compile cpu 15 -- /usr/bin/g++ -std=c++17 -O2 -I"$L/include" -I"$L/ggml/include" "$D/i47-l41-reciprocal-transfer.cpp" -L"$B" -Wl,-rpath,"$B" -lllama -lggml -lggml-base -ldl -o "$D/i47-l41-reciprocal-transfer"
sha256sum "$D/i47-l41-reciprocal-transfer"
bash "$V/lease-step.sh" r32-i47-prepare cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$D/i47-l41-transfer-v1.py" prepare
sha256sum "$O/plan.json" "$O/vectors.bin" "$O/inputs.txt" "$D/i47-l41-reciprocal-transfer" > "$O/prepare.sha256"
cat "$O/prepare.sha256"
check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
sha256sum -c "$O/prepare.sha256"
bash "$V/lease-step.sh" r32-i47-runtime gpu 15 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/i47-l41-reciprocal-transfer" "$M" "$O/vectors.bin" "$O/inputs.txt" "$O/raw" "$B/libllama.so"
sha256sum -c "$O/prepare.sha256"
bash "$V/lease-step.sh" r32-i47-analyze cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$D/i47-l41-transfer-v1.py" analyze
sha256sum "$O/result.json"
bash "$R/r29-depth-study-v1/lease-json-fixed-v2.sh" status
