#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
O=$D/i31-myanmar-digit-pair-v1
V=$R/r30-k64-distill-v2
E=$HOME/miniconda3/envs/mt-pruning/bin/python
S=$D/i31-myanmar-digit-pair-v1.py
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$S")" = b8566270ed2a84764b1f2f8aa7f15e580b792fc7
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
test ! -e "$O"; test ! -e "$R/r32-i31-myanmar-digit-pair-v1"
bash "$V/lease-step.sh" r32-i31-myanmar-digit-pair-prepare cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$S" prepare
bash "$V/lease-step.sh" r32-i31-myanmar-digit-pair-plan cpu 15 -- "$E" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-i31-myanmar-digit-pair-v1 "$O/panel.json" --note "I31 fixed new-source original and Myanmar-digit-to-ASCII pairs, diagnostic only" --model "fusion=$D/anchor-fusion-v1/k64-q4mp.gguf"
"$E" -I -B -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["rows"]==24 and d["max_requests"]==25 and {m["name"]:m["sha256"] for m in d["models"]}=={"fusion":"a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"}' "$O/eval-plan.json"
h=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1)
bash "$V/lease-step.sh" r32-i31-myanmar-digit-pair-v1 gpu 25 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r32-i31-myanmar-digit-pair-analyze cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$S" analyze
sha256sum "$O/result.json"
