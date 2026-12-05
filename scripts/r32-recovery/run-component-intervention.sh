#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/component-intervention-v1; W=$D/whole-model-wave-v1; V=$R/r30-k64-distill-v2
PY=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 89ce681d935075687c213e7ad92fb950553da6eb4c7ad3939692508da8ffe06d "$D/component-intervention.py"
check 7f9f6ef551e0a4577421f4717960bd342b65d00eef4009fcac9e97cee6fca515 "$W/result.json"
check e5621e3be79fd6cad66a85df73c46cc88b4c1c977b53385f2463bf7b305f64c8 "$W/inputs.txt"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$R/r31-k64-small-v1/flores-zhmy200.json"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
bash "$V/lease-step.sh" r32-component-intervention-build-v1 cpu 20 -- "$PY" -I -B "$D/component-intervention.py"
"$PY" -I -B - "$R" "$O" "$W" <<'PY'
import pathlib as P,json,hashlib,sys
R,O,W=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((O/"receipt.json").read_text());assert r["status"]=="ACTUAL_EXACT_COMPLEMENTARY_COMPONENT_INTERVENTIONS" and set(r["models"])=={"attention","ffn"}
assert r["models"]["attention"]["selected_count"]==192 and r["models"]["ffn"]["selected_count"]==144
for n,h in json.loads((W/"plan.json").read_text())["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
PY
"$PY" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-component-intervention-native200-v1 "$R/r31-k64-small-v1/flores-zhmy200.json" --note "Exact complementary deployed weight interventions of fusion on s214: attention-only vs FFN-only. Reuse s214/full fusion endpoints." --model "attention=$O/attention.gguf" --model "ffn=$O/ffn.gguf"
PH=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1)
bash "$V/lease-step.sh" r32-component-intervention-native200-v1 gpu 45 --hold-akg-lock -- "$PY" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$PH"
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
for arm in attention ffn; do
 bash "$V/lease-step.sh" "r32-component-intervention-trace-$arm" gpu 20 --hold-akg-lock -- "$D/capture-wave" "$O/$arm.gguf" 64 "$W/inputs.txt" "$O/$arm" both >"$O/$arm.log" 2>&1
done
echo COMPONENT_INTERVENTION_COMPLETE
