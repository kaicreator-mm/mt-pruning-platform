#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/attention-layer-band-v1; S=$D/semantic-contrast-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 31214079abc6f7b5a3e695bf149c7736cde37f2f37482fab4ace8d2ec65ecd46 "$S/plan.json"
check 01d5ddea93ecb221520a816ab3085a326de9b279275de46cf11417c8e4d7493d "$S/inputs.txt"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
bash "$V/lease-step.sh" r32-attention-band-build-v1 cpu 20 -- "$P" -I -B "$D/attention-layer-band.py" build
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
for arm in hot other; do
 H=$("$P" -c 'import json,sys;print(json.load(open(sys.argv[1]))["models"][sys.argv[2]]["sha256"])' "$O/receipt.json" "$arm")
 check "$H" "$O/$arm.gguf"
 bash "$V/lease-step.sh" "r32-attention-band-v1-$arm" gpu 15 --hold-akg-lock -- "$D/capture-wave" "$O/$arm.gguf" 64 "$S/inputs.txt" "$O/$arm" off >"$O/$arm.log" 2>&1
done
"$P" -I -B "$D/attention-layer-band.py" analyze
echo ATTENTION_BAND_COMPLETE
