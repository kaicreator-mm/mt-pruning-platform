#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/boundary-recovery-v2; V=$R/r30-k64-distill-v2; PY=$HOME/miniconda3/envs/mt-pruning/bin/python
T=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 9bfd2a2fb8102662950a89b44dfdb951cb269e63825497ba5307d4397e26c455 "$D/boundary-recovery-v2.py"
check bae506b55f75c0f35c8242cf545e54d8843b4c7405b625bfe8df7f3ad676d7a4 "$O/plan.json"
check 00ca8eb4a12c5fae4733339179a8edd24b71b69410c2f039db9576ed17c9f845 "$O/panel.json"
check f2b3d282f1ff90e34e9bfe8a1a7e07e3d9e023668af572fec8979bf66f88d653 "$O/source-review.json"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619 "$T"
"$PY" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-boundary-recovery-v2 "$O/panel.json" --note "Seven selected semantic error probes and one clean-prompt control; source review pending, no training." --model "teacher=$T,n_cpu_moe=14"
PH=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1)
bash "$V/lease-step.sh" r32-boundary-recovery-v2 gpu 20 --hold-akg-lock -- "$PY" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$PH"
"$PY" -I -B "$D/boundary-recovery-v2.py" pack
echo BOUNDARY_RECOVERY_V2_COMPLETE
