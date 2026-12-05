#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/semantic-contrast-v1; C=$D/component-intervention-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 7bd6f13669637ec7a5307419a12b611eef21617ebda3111e134013d76ca27f35 "$D/semantic-contrast.py"
check 31214079abc6f7b5a3e695bf149c7736cde37f2f37482fab4ace8d2ec65ecd46 "$O/plan.json"
check 01d5ddea93ecb221520a816ab3085a326de9b279275de46cf11417c8e4d7493d "$O/inputs.txt"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
for arm in 0 A F AF; do
 case "$arm" in
  0) M=$R/r30-distill-v3/delivery/r30-distill-v3-lr1e4-s214/k64-q4mp.gguf; H=e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956;;
  A) M=$C/attention.gguf; H=a7c03fb9217629581c59f01ae492fd1f9d40d035720011a181aa514dc37698c2;;
  F) M=$C/ffn.gguf; H=a25e442403b4bef8aba3c8605d74969384b625c4ddd40c0ae72ee0e13b2d9b5b;;
  AF) M=$D/anchor-fusion-v1/k64-q4mp.gguf; H=a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170;;
 esac
 check "$H" "$M"
 bash "$V/lease-step.sh" "r32-semantic-contrast-v1-$arm" gpu 15 --hold-akg-lock -- "$D/capture-wave" "$M" 64 "$O/inputs.txt" "$O/$arm" off >"$O/$arm.log" 2>&1
done
"$P" -I -B "$D/semantic-contrast.py" analyze
echo SEMANTIC_CONTRAST_COMPLETE
