#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/i13-cross-layer-v1; J=$D/i12-expert-swap-v1; B=$R/r28-flex/build/bin; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; M=$D/anchor-fusion-v1/k64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 9a3655121811e43f5219da588a101d37bd29a54400a24d65da2756cf454fd9bc "$O/plan.json"
check 0563ec5617a9b75b47afa6e8958db05c5b4daa9b89247887bc729f40ca3ac5ad "$D/i13-cross-layer.py"
check ed6fab348c4b837b52f613c283ebe59155effb3a893a541eac6908c9cddf2a82 "$D/i13-cross-layer"
check 5f5ea529821a5750fcf8eab11a0c21024b88ab9eb8356ad4c873466ae1f45f64 "$O/expert40.bin"
check 7120613a453ca69a05a952631732fb5c937cf1c8470e2220407857a6dad48bea "$J/expert.bin"
check 4da371e22515cf33eed9589160ce047287f3cf64a46bdc5c43237176d064f68a "$J/inputs.txt"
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
 if bash "$V/lease-step.sh" "r32-i13-cross-layer-$i" gpu 10 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/i13-cross-layer" "$M" "$O/expert40.bin" "$J/expert.bin" "$J/inputs.txt" "$O/raw" "$B/libllama.so"; then rc=0; break; else rc=$?; fi
 test "$rc" -eq 75 || exit "$rc"; sleep 30
done
test "$rc" -eq 0
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 "$E" -I -B "$D/i13-cross-layer.py" analyze
