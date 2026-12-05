#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/matched-pilot-v1; V=$R/r30-k64-distill-v2
TPY=$R/r29-k64-qlora-feas-v1/venv/bin/python; PY=$HOME/miniconda3/envs/mt-pruning/bin/python
PANEL=$R/r31-k64-small-v1/flores-zhmy200.json
PH=975c485bc7f9b373ae6affa8c5b6e1583c88a7cd3bcd56ef5bb37ce6520db2c3
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check ae66679b3880eae4133224b944868c3b165dfdc76a6202ae977e264aecd65dd2 "$D/matched-pilot.py"
check "$PH" "$O/plan.json"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$PANEL"
check 6abf1759e4c53c46330cdbf673d8a3210f360cf39c1bf244f8f00cef554264db "$V/export-mp.sh"
check 61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77 "$V/merge-v3.py"
check fb961d8299a326e832380b2e8ca9a4ed3a43b1895149caaa0b2b30cd12da3552 "$V/verify-mp.py"
check 04f9ba1f46aed41b1adfefd8bac80ccc375af331559c78b8657988e5c79fd17b "$V/mp-rules.txt"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check 38d24658a84ce53772a022e5404b45a6497121360c213fab21106cd905894e9f "$O/complete.json"
"$PY" -I -B - "$O" "$PH" <<'PY'
import pathlib,json,hashlib,sys
O=pathlib.Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text());r=read(O/"complete.json");assert r["plan_sha256"]==sys.argv[2] and set(r["arms"])=={"ce","ce_plus_kd"}
for n,v in r["arms"].items():
 p=O/n;assert sha(p/"receipt.json")==v["receipt_sha256"] and sha(p/"step-000012.pt")==v["checkpoint_sha256"] and sha(p/"steps.jsonl")==v["steps_sha256"];assert len((p/"steps.jsonl").read_text().splitlines())==12
print("MATCHED_OPTIMIZER_COMPLETE",sha(O/"complete.json"))
PY
for arm in ce ce_plus_kd; do
 ck="$O/$arm/step-000012.pt"; ch=$(sha256sum "$ck"|cut -d' ' -f1)
 name="r30-r32-pilot-v1-${arm//_/-}"
 bash "$V/export-mp.sh" "$name" "$ck" "$ch" k64 "$V/mp/robust64-q4mp.gguf"
done
"$PY" -I -B - "$R" <<'PY'
import pathlib,json,sys
R=pathlib.Path(sys.argv[1])
for n in ("ce","ce_plus_kd"):
 p=R/"r30-distill-v3/delivery"/("r30-r32-pilot-v1-"+n.replace("_","-"))/"q4mp-receipt.json"
 r=json.loads(p.read_text());assert r["verify"]=="PASS_MIXED_PRECISION_PROVENANCE" and r["same_untouched"]==430 and r["checkpoint_step"]==12
PY
"$PY" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-matched-pilot-native200-v1 "$PANEL" --note "Matched 12-step CE vs CE+KD mechanism pilot; same greedy, existing development panel, not release quality." --model "ce=$R/r30-distill-v3/delivery/r30-r32-pilot-v1-ce/k64-q4mp.gguf" --model "ce_plus_kd=$R/r30-distill-v3/delivery/r30-r32-pilot-v1-ce-plus-kd/k64-q4mp.gguf"
EH=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1)
bash "$V/lease-step.sh" r32-matched-pilot-native200-v1 gpu 45 --hold-akg-lock -- "$PY" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$EH"
echo R32_MATCHED_PILOT_NATIVE200_COMPLETE
