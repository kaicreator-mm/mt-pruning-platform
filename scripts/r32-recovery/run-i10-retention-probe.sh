#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/i10-retention-source-v1; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 6d396bad8a871e282780a6dd22d9dfcc070ac997f7e5e2411518307f81482924 "$O/panel.json"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$D/anchor-fusion-v1/k64-q4mp.gguf"
"$E" -I -B "$V/make-eval-plan.py" "$O/probe-plan.json" r32-i10-retention-probe-v1 "$O/panel.json" --note "train-only retention source probe; actual anchor outputs need source review; no quality claim or new training" --model "fusion=$D/anchor-fusion-v1/k64-q4mp.gguf"
h=$(sha256sum "$O/probe-plan.json"|cut -d" " -f1)
rc=75
for i in 1 2 3; do
 test ! -e "$R/r32-i10-retention-probe-v1"
 if bash "$V/lease-step.sh" r32-i10-retention-probe-v1 gpu 15 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/probe-plan.json" "$h"; then rc=0; break; else rc=$?; fi
 test "$rc" -eq 75 || exit "$rc"; sleep 30
done
test "$rc" -eq 0
test -s "$R/r32-i10-retention-probe-v1/complete.json"
sha256sum "$R/r32-i10-retention-probe-v1/result.json"
