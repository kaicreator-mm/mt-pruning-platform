#!/bin/bash
# I27 fresh-context incremental witness; exact existing sources and runtime.
# CPU-only build and prepare, then serial shared GPU lease. No forced token or training.
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
V=$R/r30-k64-distill-v2
B=$R/r28-flex/build/bin
L=$R/r28-flex/llama.cpp
E=$HOME/miniconda3/envs/mt-pruning/bin/python
O=$D/i27-incremental-witness-v1
W=$D/i25-matched-first-v1
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$D/i27-incremental-witness.cpp")" = 0ef2e30e2d7c237dbf47790723dd08dccba68835
test "$(git hash-object "$D/i27-incremental-witness.py")" = 727c5b03285094bc8b199d6442d60329ee4bd3c6
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check a011fedf8d08d01786d6c4a0b99db993788c3f8b826c21569dbf6d9afd18e9f6 "$D/plan.json"
"$E" -I -B - "$D" "$B" <<'PY'
import hashlib,json,pathlib,sys
d,b=map(pathlib.Path,sys.argv[1:])
assert all(hashlib.sha256((b/n).read_bytes()).hexdigest()==h for n,h in json.loads((d/"plan.json").read_text())["runtime_hashes"].items())
PY
test ! -e "$D/i27-incremental-witness"
test ! -e "$O"
# Explicit SONAME paths avoid the historical -llama (liblama) spelling error.
bash "$V/lease-step.sh" r32-i27-build-v3 cpu 15 -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" /usr/bin/g++ -std=c++17 -O2 -I"$L/include" -I"$L/ggml/include" "$D/i27-incremental-witness.cpp" -Wl,-rpath,"$B" -Wl,-rpath-link,"$R/r20-r1/conda/lib" "$B/libllama.so.1.1.0" "$B/libggml.so.1.1.0" "$B/libggml-base.so.1.1.0" -o "$D/i27-incremental-witness"
sha256sum "$D/i27-incremental-witness"
bash "$V/lease-step.sh" r32-i27-prepare cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" "$E" -I -B "$D/i27-incremental-witness.py" prepare
sha256sum "$O/plan.json" "$O/ce.txt" "$O/first.txt"
for arm in ce first; do
 case "$arm" in ce) h=be7c36121e09c44f6cd1c68b24ff15ecb41b6acfb9a60eefda358b0968bc6bf7;; first) h=a63326b07758ee4bdca6944e10ce0776908c3dd1d5d9ba06a721ae8d89eb3e11;; esac
 check "$h" "$W/$arm/k64-q4mp.gguf"
 bash "$V/lease-step.sh" "r32-i27-$arm" gpu 25 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/i27-incremental-witness" "$W/$arm/k64-q4mp.gguf" "$O/$arm.txt" "$O/$arm"
done
bash "$V/lease-step.sh" r32-i27-analyze cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" "$E" -I -B "$D/i27-incremental-witness.py" analyze
sha256sum "$O/result.json"
