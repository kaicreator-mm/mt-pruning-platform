#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/whole-model-wave-v1; V=$R/r30-k64-distill-v2; PY=$HOME/miniconda3/envs/mt-pruning/bin/python
A=$R/r30-distill-v3/delivery/r30-distill-v3-lr1e4-s214/k64-q4mp.gguf
B=$R/r30-distill-v3/delivery/r30-r31-scale-wave01-risk-v1-s250/k64-q4mp.gguf
F=$D/anchor-fusion-v1/k64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 475e6b2b952e0a9d098c5a136dff0a947c43b8337badc2b252f1b526d013b2c1 "$D/whole-model-wave.py"
check 13f8eb0cc4e0f3522fe4c783c65dbff616979546e3270ee219998147b3fb4fcc "$O/plan.json"
check e5621e3be79fd6cad66a85df73c46cc88b4c1c977b53385f2463bf7b305f64c8 "$O/inputs.txt"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956 "$A"
check b4f307f1307a859a220ae15ffd727a8595cf74ff7a20d07a57bab6ddc2ac0667 "$B"
check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$F"
"$PY" -I -B - "$R" "$O" <<'PY'
import pathlib as P,json,hashlib,sys
R,O=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for n,h in json.loads((O/"plan.json").read_text())["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
for arm in s214 s250 fusion; do
 case "$arm" in s214) M=$A;; s250) M=$B;; fusion) M=$F;; esac
 bash "$V/lease-step.sh" "r32-whole-model-v1-$arm" gpu 20 --hold-akg-lock -- "$D/capture-wave" "$M" 64 "$O/inputs.txt" "$O/$arm" both >"$O/$arm.log" 2>&1
done
"$PY" -I -B "$D/whole-model-wave.py" analyze
echo WHOLE_MODEL_WAVE_COMPLETE
