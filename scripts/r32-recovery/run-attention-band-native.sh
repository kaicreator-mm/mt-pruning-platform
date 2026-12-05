#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/attention-layer-band-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check f210d54df8e9f260c85401fdadb048e838b840e78cf9889540ff214de92a6e87 "$O/receipt.json"
check c40aac1546356db44e165f069e4f17f9f220f9afd77fa30631122418bdac43ae "$O/result.json"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$R/r31-k64-small-v1/flores-zhmy200.json"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 9fb885c8c94a7a705a192821d1db18cc1a0aaad09a938323e8b4bc570713bfc5 "$O/hot.gguf"
check bf27eafb020f46ea3dce0ad2719325aa04854c867587b74909ed211dbc7315ef "$O/other.gguf"
"$P" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-attention-band-native200-v1 "$R/r31-k64-small-v1/flores-zhmy200.json" --note "Complementary hotspot vs other Attention layer bands, same s214 anchor, reuse historical full Attention endpoint." --model "hot=$O/hot.gguf" --model "other=$O/other.gguf"
PH=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1)
"$P" -I -B - "$O/eval-plan.json" "$D/component-intervention-v1/eval-plan.json" <<'PY'
import json,sys
a,b=[json.load(open(p)) for p in sys.argv[1:]]
assert a["runtime_hashes"]==b["runtime_hashes"] and a["panel_sha256"]==b["panel_sha256"] and a["max_requests"]==404
fields=("binary","n_cpu_moe","ctx","batch","extra_args","env","request")
assert all(all(m[k]==b["models"][0][k] for k in fields) for m in a["models"])
PY
echo "PLAN_SHA $PH"
bash "$V/lease-step.sh" r32-attention-band-native200-v1 gpu 45 --hold-akg-lock -- "$P" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$PH"
"$P" -I -B "$D/analyze-attention-band-native.py"
echo NATIVE_ATTENTION_BAND_COMPLETE
