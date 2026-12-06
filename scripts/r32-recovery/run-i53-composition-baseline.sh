#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; O=$D/i53-composition-baseline-v1
test "$(git hash-object "$D/i53-composition-baseline.py")" = eacd507a6edd20712b58422df145e8ad9ef32baf
test ! -e "$O"; test ! -e "$R/r32-i53-composition-baseline-v1"
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
bash "$V/lease-step.sh" r32-i53-composition-prepare cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -B "$D/i53-composition-baseline.py" prepare
sha256sum "$O/panel.json" "$O/roles.json"
bash "$V/lease-step.sh" r32-i53-composition-plan cpu 10 -- "$E" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-i53-composition-baseline-v1 "$O/panel.json" --note "I53 fixed source concept and matched ordinary baseline no training" --model "fusion=$D/anchor-fusion-v1/k64-q4mp.gguf"
"$E" -c 'import json,sys;p=json.load(open(sys.argv[1]));assert p["rows"]==48 and p["max_requests"]==50 and p["models"][0]["sha256"]=="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"' "$O/eval-plan.json"
h=$(sha256sum "$O/eval-plan.json"|cut -d" " -f1); echo PLAN=$h
bash "$V/lease-step.sh" r32-i53-composition-baseline-v1 gpu 20 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r32-i53-composition-analyze cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -B "$D/i53-composition-baseline.py" analyze
sha256sum "$O/result.json"
