#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; W=$D/teacher-cache-v1
PY=$HOME/miniconda3/envs/mt-pruning/bin/python
T=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
umask 077
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 22322d5b0f924a9da4ae837d63e1c20a09281cf1ae6ab3b5c6dad5978e829345 "$D/teacher-cache.py"
check 31a730159ee65e1c23a574e704f0c3610b932d6ae868169d8ee36c7a3a0a3123 "$W/plan.json"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check 5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619 "$T"
"$PY" -I -B - "$D" "$W" "$R" <<'PY'
import pathlib,json,hashlib,sys
D,W,R=map(pathlib.Path,sys.argv[1:]);read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
l=read(pathlib.Path.home()/".cache/v100-shared-lease/lease.json");assert l["project"]=="mt-pruning-platform" and l["batch"]==l["unit"]=="r32-teacher-cache-v1" and l["kind"]=="gpu"
p=read(W/"plan.json");assert sha(W/"inputs.txt")==p["input_sha256"];assert len(p["rows"])==32
for n,h in read(D/"plan.json")["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
assert read(D/"repeat-result.json")["status"]=="PASS_NO_OBSERVER_REPEAT_GATE"
assert read(D/"capture-complete.json")["plan_sha256"]==sha(D/"plan.json")
PY
echo KD_CAPTURE_BEGIN
"$D/capture-wave" "$T" 128 "$W/inputs.txt" "$W/teacher" off >"$W/teacher.log" 2>&1
"$PY" -I -B "$D/teacher-cache.py" pack
echo KD_CAPTURE_END
