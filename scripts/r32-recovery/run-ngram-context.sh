#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/ngram-context-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 88cc8715b1c035e4865783df9040af2565a3cd94ef6deaf725ce102547352864 "$O/selection.json"
check 66e75c6a1394e2d2d7aa5b8c27fa6a1a409ecab7fc3e2aa4323a984e05e2e479 "$O/retrieved.json"
check 427ea20efaa93d8133dc28e17695014358500652f3514c5c494b9f6e81f94545 "$O/control.json"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
M=$D/anchor-fusion-v1/k64-q4mp.gguf
check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
for arm in retrieved control; do
 N=r32-ngram-context-$arm-v1
 "$P" -I -B "$V/make-eval-plan.py" "$O/$arm-plan.json" "$N" "$O/$arm.json" --note "Source-only ngram context retrieval versus unrelated example; same fusion." --model "fusion=$M"
 PH=$(sha256sum "$O/$arm-plan.json"|cut -d' ' -f1)
 bash "$V/lease-step.sh" "$N" gpu 20 --hold-akg-lock -- "$P" -I -B "$V/evaluate-models.py" "$O/$arm-plan.json" "$PH"
done
"$P" -I -B "$D/analyze-ngram-context.py"
echo NGRAM_CONTEXT_COMPLETE
