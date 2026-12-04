#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo 'usage: export_checkpoint.sh CHECKPOINT CHECKPOINT_SHA PLAN_SHA';exit 64; }
CK=$1; CH=$2; PH=$3
R=$HOME/.cache/mt-pruning; D=$R/r30-k64-distill-v2
PY=$R/r29-k64-qlora-feas-v1/venv/bin/python
check(){ echo "$1  $2" | sha256sum -c --status; }
check "$CH" "$CK"
check 6abf1759e4c53c46330cdbf673d8a3210f360cf39c1bf244f8f00cef554264db "$D/export-mp.sh"
check 61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77 "$D/merge-v3.py"
check fb961d8299a326e832380b2e8ca9a4ed3a43b1895149caaa0b2b30cd12da3552 "$D/verify-mp.py"
check 04f9ba1f46aed41b1adfefd8bac80ccc375af331559c78b8657988e5c79fd17b "$D/mp-rules.txt"
check de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d "$D/mp/robust64-q4mp.gguf"
ARM=$("$PY" -I -B - "$CK" "$CH" "$PH" <<'PY'
import pathlib,json,sys,torch
p=pathlib.Path(sys.argv[1]);r=json.loads(p.with_suffix(".json").read_text());s=torch.load(p,map_location="cpu",weights_only=True)
assert r["sha256"]==sys.argv[2] and r["plan_sha256"]==s["plan_sha256"]==sys.argv[3] and r["step"]==s["step"]
assert s["schema"]==2 and s["config"]["variant"]=="k64" and s["config"]["mask_sha256"]=="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3"
assert p.parent.name.startswith("r30-r31-scale-")
print(p.parent.name+"-s"+str(s["step"]))
PY
)
bash "$D/export-mp.sh" "$ARM" "$CK" "$CH" k64 "$D/mp/robust64-q4mp.gguf"
