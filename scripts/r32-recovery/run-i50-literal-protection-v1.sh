#!/bin/bash
# I50: bounded, no mutation to incumbent or prior results; stage exact source first.
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; O=$D/i50-literal-protection-v1
cd "$D"
test "$(git hash-object i50_literal_protection.py)" = c3aa4b2569fc67c1ce852f328ae6fa0ef3ce1fd9
test "$(git hash-object test_i50_literal_protection.py)" = 7c656c2e7219eb2f7b44adca48f8efc025836bc8
test "$(git hash-object i50-literal-protection-v1.py)" = be7ee12ea456a54b6999b8bae5c923299d0defc4
test ! -e "$O"; test ! -e "$R/r32-i50-literal-protection-v1"
"$E" -B -m unittest -v test_i50_literal_protection
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
bash "$V/lease-step.sh" r32-i50-prepare cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -B "$D/i50-literal-protection-v1.py" prepare
sha256sum "$O/panel.json" "$O/pairs.json"
bash "$V/lease-step.sh" r32-i50-plan cpu 10 -- "$E" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-i50-literal-protection-v1 "$O/panel.json" --note "I50 reversible source-only literal markers, exploratory paired test" --model "fusion=$D/anchor-fusion-v1/k64-q4mp.gguf"
"$E" -c 'import json,sys; p=json.load(open(sys.argv[1]));assert p["rows"]==24 and p["max_requests"]==26 and p["models"][0]["sha256"]=="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"' "$O/eval-plan.json"
h=$(sha256sum "$O/eval-plan.json"|cut -d" " -f1); echo PLAN=$h
bash "$V/lease-step.sh" r32-i50-literal-protection-v1 gpu 20 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r32-i50-analyze cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -B "$D/i50-literal-protection-v1.py" analyze
sha256sum "$O/result.json"
