#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/boundary-margin-v1; V=$R/r30-k64-distill-v2
PY=$HOME/miniconda3/envs/mt-pruning/bin/python
B=$V/mp/robust64-q4mp.gguf; C=$R/r30-distill-v3/delivery/r30-r32-boundary-v1-ce/k64-q4mp.gguf; W=$R/r30-distill-v3/delivery/r30-r32-boundary-v1-boundary-ce/k64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check d1f438b97167799a51d34de1ea181047399655478f22a851ba16c16b6516875a "$D/boundary-margin.py"
check 98506c50b00d52bdea261408ff2c51678216fc77a475a84803a103cc1ed6b6c3 "$O/plan.json"
check fd45829e805cc3ef643e3866ff9139bcd2933cc310347f2a87993116af0e787c "$O/inputs.txt"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d "$B"
check e162e85133bf7f6f17fbcd12fdcb97c937c20b450ebc7a2043fa87937d334db7 "$C"
check 49a2d3c4e5c92e8d9516b7cd322296f00cff853df81a16e5a01e0e51934c86ae "$W"
"$PY" -I -B - "$R" "$D" <<'PY'
import pathlib as P,json,hashlib,sys
R,D=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for n,h in json.loads((D/"plan.json").read_text())["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
for arm in base ce boundary_ce; do
 case "$arm" in base) M=$B;; ce) M=$C;; boundary_ce) M=$W;; esac
 name="r32-boundary-margin-v1-$(printf '%s' "$arm"|tr _ -)"
 bash "$V/lease-step.sh" "$name" gpu 10 --hold-akg-lock -- "$D/capture-wave" "$M" 64 "$O/inputs.txt" "$O/$arm" off >"$O/$arm.log" 2>&1
done
"$PY" -I -B "$D/boundary-margin.py" analyze
echo BOUNDARY_MARGIN_COMPLETE
