#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; O=$D/i58-primary-cohort-v1; E=$HOME/miniconda3/envs/mt-pruning/bin/python
test "$(git hash-object "$D/i58-baseline.py")" = 7770b717b9b99c452cb416f64ea9d1e1394b4f57
test ! -e "$O/eval-plan.json"; test ! -e "$R/r32-i58-primary-baseline-v1"
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 93404afad0ea9cf1949691fa1b32b9e1b8077d5a2309c24875d929bb165e1c2b "$O/panel.json"
bash "$V/lease-step.sh" r32-i58-baseline-plan cpu 10 -- "$E" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-i58-primary-baseline-v1 "$O/panel.json" --note "I58 fixed prospective 40-source baseline, no training/native200" --model "fusion=$D/anchor-fusion-v1/k64-q4mp.gguf" --model "primary_fusion=$D/i56-primary-transfer-v1/primary_fusion.gguf"
"$E" -I -B - "$O/eval-plan.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]));assert p['rows']==40 and p['max_requests']==84
assert {r['name']:r['sha256'] for r in p['models']}=={'fusion':'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170','primary_fusion':'14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'}
PY
h=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1); echo PLAN=$h
bash "$V/lease-step.sh" r32-i58-primary-baseline-v1 gpu 20 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r32-i58-baseline-readback cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -I -B "$D/i58-baseline.py"
sha256sum "$O/baseline-result.json"
