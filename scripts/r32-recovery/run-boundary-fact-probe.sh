#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/boundary-fact-probe-v1; W=$D/boundary-weighted-pilot-v1; E=$R/r32-boundary-weighted-native200-v1; V=$R/r30-k64-distill-v2
PY=$HOME/miniconda3/envs/mt-pruning/bin/python
CE=$R/r30-distill-v3/delivery/r30-r32-boundary-v1-ce/k64-q4mp.gguf
BC=$R/r30-distill-v3/delivery/r30-r32-boundary-v1-boundary-ce/k64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check e04c6863f8731d11d6ec8cb54b69a662f6a2c2eb84b18bcf5d15e303150de7f3 "$D/boundary-fact-probe.py"
check a4d3338f44811b8559c7eb33b7da1fc669d9aa664f0c21e65eedf796d55b2273 "$O/panel.json"
check 400612806bbc76ca6a3e469a4c9a8f7903d62cd4922f41b383f64b8df8d5729a "$O/plan.json"
check aee42dfa6e99be870a38c345bf46f898103484134a430043dc0dd57d78424e18 "$O/training-log-analysis.json"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check e162e85133bf7f6f17fbcd12fdcb97c937c20b450ebc7a2043fa87937d334db7 "$CE"
check 49a2d3c4e5c92e8d9516b7cd322296f00cff853df81a16e5a01e0e51934c86ae "$BC"
"$PY" -I -B - "$E" "$W" <<'PY'
import pathlib as P,json,sys,hashlib
E,W=map(P.Path,sys.argv[1:]);read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=read(E/"admission.json");c=read(E/"complete.json");assert c["requests"]==404 and c["result_sha256"]==sha(E/"result.json") and a["panel_sha256"]=="2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63"
assert {m["name"]:m["sha256"] for m in a["models"]}=={"ce":"e162e85133bf7f6f17fbcd12fdcb97c937c20b450ebc7a2043fa87937d334db7","boundary_ce":"49a2d3c4e5c92e8d9516b7cd322296f00cff853df81a16e5a01e0e51934c86ae"}
print("NATIVE200_COMPLETE",sha(E/"result.json"),flush=True)
PY
"$PY" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-boundary-fact-probe-v1 "$O/panel.json" --note "8 trained target facts,6 fit-disjoint known error sources; diagnostic only, no reference score." --model "ce=$CE" --model "boundary_ce=$BC"
PH=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1)
bash "$V/lease-step.sh" r32-boundary-fact-probe-v1 gpu 20 --hold-akg-lock -- "$PY" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$PH"
"$PY" -I -B "$D/boundary-fact-probe.py" pack
echo BOUNDARY_FACT_PROBE_COMPLETE
