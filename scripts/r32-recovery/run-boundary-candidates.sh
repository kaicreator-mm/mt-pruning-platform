#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/boundary-candidates-v2; V=$R/r30-k64-distill-v2; PY=$HOME/miniconda3/envs/mt-pruning/bin/python
S=$V/mp/robust64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check ce57aefde924486191955ea12bcbb204b9ea57a2bb667ad735aff92395d0d150 "$O/panel.json"
check 781d68b0eea48d36906f56f5519f31b0120f631186823e95d8fdd7f1d2785f74 "$O/plan.json"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d "$S"
"$PY" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-boundary-rollout-v2 "$O/panel.json" --note "24 new historical train sources, source-semantic screening pending, no release or training." --model "base=$S"
PH=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1)
bash "$V/lease-step.sh" r32-boundary-rollout-v2 gpu 20 --hold-akg-lock -- "$PY" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$PH"
echo BOUNDARY_ROLLOUT_V2_COMPLETE
