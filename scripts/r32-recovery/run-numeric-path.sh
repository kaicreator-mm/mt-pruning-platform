#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/numeric-path-v1; V=$R/r30-k64-distill-v2; PY=$HOME/miniconda3/envs/mt-pruning/bin/python
B=$V/mp/robust64-q4mp.gguf; C=$R/r30-distill-v3/delivery/r30-r32-boundary-v1-ce/k64-q4mp.gguf; W=$R/r30-distill-v3/delivery/r30-r32-boundary-v1-boundary-ce/k64-q4mp.gguf; T=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check c8c7efd06d6115d935411c153bbc4f370c13f701216aef634c6dcfccfb719b8b "$D/numeric-path.py"
check 9e14407870c9d0c00bcc17e5e77a6597a8da663c393d8b2710dc6b77d2893b5d "$O/plan.json"
check 073cd5886968d8d48aa48980e29f465a7261b243926259b73c8272f5be748de0 "$O/inputs.txt"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d "$B"
check e162e85133bf7f6f17fbcd12fdcb97c937c20b450ebc7a2043fa87937d334db7 "$C"
check 49a2d3c4e5c92e8d9516b7cd322296f00cff853df81a16e5a01e0e51934c86ae "$W"
check 5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619 "$T"
"$PY" -I -B - "$R" "$D" <<'PY'
import pathlib as P,json,hashlib,sys
R,D=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for n,h in json.loads((D/"plan.json").read_text())["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
for arm in base ce boundary_ce teacher; do
 width=64
 case "$arm" in base) M=$B;; ce) M=$C;; boundary_ce) M=$W;; teacher) M=$T; width=128;; esac
 name="r32-numeric-path-v1-$(printf '%s' "$arm"|tr _ -)"
 bash "$V/lease-step.sh" "$name" gpu 15 --hold-akg-lock -- "$D/capture-wave" "$M" "$width" "$O/inputs.txt" "$O/$arm" off >"$O/$arm.log" 2>&1
done
"$PY" -I -B "$D/numeric-path.py" analyze
echo NUMERIC_PATH_COMPLETE
