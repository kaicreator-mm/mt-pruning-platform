#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
O=$D/i32-speech-act-v1
V=$R/r30-k64-distill-v2
E=$HOME/miniconda3/envs/mt-pruning/bin/python
S=$D/i32-speech-act-v1.py
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$S")" = 8b731241d1a32e60858d2bb75c7780f706676cdc
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
test ! -e "$O"; test ! -e "$R/r32-i32-speech-act-v1"
bash "$V/lease-step.sh" r32-i32-speech-act-prepare cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$S" prepare
bash "$V/lease-step.sh" r32-i32-speech-act-plan cpu 15 -- "$E" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-i32-speech-act-v1 "$O/panel.json" --note "I32 speech-act source contrasts, teacher and Fusion, diagnostic only" --model "fusion=$D/anchor-fusion-v1/k64-q4mp.gguf" --model "teacher=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf"
"$E" -I -B -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["rows"]==8 and d["max_requests"]==18 and {m["name"]:m["sha256"] for m in d["models"]}=={"fusion":"a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170","teacher":"5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"}' "$O/eval-plan.json"
h=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1)
bash "$V/lease-step.sh" r32-i32-speech-act-v1 gpu 25 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r32-i32-speech-act-analyze cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$S" analyze
sha256sum "$O/result.json"
