#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/anchor-fusion-v1; V=$R/r30-k64-distill-v2; PY=$HOME/miniconda3/envs/mt-pruning/bin/python
PANEL=$R/r31-k64-small-v1/flores-zhmy200.json
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 6f0d118911727a8551ece7c3cac42050534cfdd50b06c854da7952771c987f35 "$D/anchor-fusion.py"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$PANEL"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
bash "$V/lease-step.sh" r32-anchor-fusion-build-v1 cpu 20 -- "$PY" -I -B "$D/anchor-fusion.py"
"$PY" -I -B - "$O" <<'PY'
import hashlib,pathlib,json,sys
O=pathlib.Path(sys.argv[1]);r=json.loads((O/"receipt.json").read_text());assert r["status"]=="COMPLETE_DEPLOYED_F16_TARGET_FUSION_RESEARCH" and r["untouched_count"]==430 and r["target_count"]==336 and r["output_bytes"]==11294002976
PY
"$PY" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-anchor-fusion-native200-v1 "$PANEL" --note "One deployment-weight fusion of strongest zh-my K64 s214 plus half s250 base-relative delta; historical s214/s250/base same panel/runtime/request reused, no training." --model "fusion=$O/k64-q4mp.gguf"
PH=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1)
bash "$V/lease-step.sh" r32-anchor-fusion-native200-v1 gpu 25 --hold-akg-lock -- "$PY" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$PH"
echo ANCHOR_FUSION_COMPLETE
