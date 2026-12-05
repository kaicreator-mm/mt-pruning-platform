#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/semantic-boundary-v1; V=$R/r30-k64-distill-v2
PY=$HOME/miniconda3/envs/mt-pruning/bin/python
T=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check e9f2ed3c3ac4c22e0cc00c3cb7c849ccff6ecbf7cc927c1ca9f51f9e3971907c "$D/semantic-boundary.py"
check 9806b5d3691e803b57eba9523ffb561718feaa17a3bff43e6cad91aa3808f9d3 "$O/panel.json"
check 3bb6f81e65c408ef9bd8634995f80f44c26c5aebf279ddddb1b230e3102772dd "$O/plan.json"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619 "$T"
"$PY" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-semantic-boundary-teacher-v1 "$O/panel.json" --note "T06 semantic boundary continuation; no reference score; no training admission." --model "teacher=$T,n_cpu_moe=14"
PH=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1)
bash "$V/lease-step.sh" r32-semantic-boundary-teacher-v1 gpu 20 --hold-akg-lock -- "$PY" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$PH"
"$PY" -I -B "$D/semantic-boundary.py" pack
echo SEMANTIC_BOUNDARY_COMPLETE
