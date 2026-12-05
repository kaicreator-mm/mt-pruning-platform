#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/student-prefix-v1; V=$R/r30-k64-distill-v2
T=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf; S=$V/mp/robust64-q4mp.gguf; PY=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check c0a94e331061207ad7284e80243f6f36796f7041b62cae3e5fffb0d753f539f1 "$D/student-prefix.py"
check 17f756dafec12d615f7aea9cdabe73c65fe358537d354d324a4200b451f56bb2 "$O/panel.json"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
"$PY" -I -B "$V/make-eval-plan.py" "$O/rollout-plan.json" r32-student-prefix-rollout-v1 "$O/panel.json" --note "T06 training-source free generation only; no quality qualification." --model "base=$S"
PH=$(sha256sum "$O/rollout-plan.json"|cut -d' ' -f1)
bash "$V/lease-step.sh" r32-student-prefix-rollout-v1 gpu 15 --hold-akg-lock -- "$PY" -I -B "$V/evaluate-models.py" "$O/rollout-plan.json" "$PH"
"$PY" -I -B "$D/student-prefix.py" select
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check 5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619 "$T"
check de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d "$S"
"$PY" -I -B - "$R" "$D" "$O" <<'PY'
import pathlib as P,json,hashlib,sys
R,D,O=map(P.Path,sys.argv[1:]);read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(O/"inputs.txt")==read(O/"prefix-plan.json")["input_sha256"]
for n,h in read(D/"plan.json")["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
bash "$V/lease-step.sh" r32-student-prefix-teacher-v1 gpu 20 --hold-akg-lock -- "$D/capture-wave" "$T" 128 "$O/inputs.txt" "$O/teacher" off >"$O/teacher.log" 2>&1
bash "$V/lease-step.sh" r32-student-prefix-student-v1 gpu 20 --hold-akg-lock -- "$D/capture-wave" "$S" 64 "$O/inputs.txt" "$O/student" off >"$O/student.log" 2>&1
"$PY" -I -B "$D/student-prefix.py" analyze
echo STUDENT_PREFIX_COMPLETE
