#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; C=$R/r33-code-v3; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; O=$R/r33-evidence-v1/e02-common-gap-v1
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
cd "$C"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$E" -B -m unittest -v test_r33_e02_common_gap
bash "$V/lease-step.sh" r33-e02-coverage cpu 10 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" "$E" -B "$C/r33_e02_common_gap.py" prepare
bash "$V/lease-step.sh" r33-e02-plan cpu 10 -- "$E" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r33-e02-common-gap-v1 "$O/panel.json" --note "R33 train-only source gap diagnostic, no training or quality qualification" --model "fusion=$D/anchor-fusion-v1/k64-q4mp.gguf" --model "primary_fusion=$D/i56-primary-transfer-v1/primary_fusion.gguf"
"$E" -I -B - "$O/eval-plan.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]));assert p['rows']==32 and p['max_requests']==68
assert {x['name']:x['sha256'] for x in p['models']}=={'fusion':'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170','primary_fusion':'14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'}
PY
h=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1);echo PLAN "$h"
bash "$V/lease-step.sh" r33-e02-common-gap-v1 gpu 20 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r33-e02-readback cpu 10 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" "$E" -B "$C/r33_e02_common_gap.py" analyze
sha256sum "$O/"*.json
