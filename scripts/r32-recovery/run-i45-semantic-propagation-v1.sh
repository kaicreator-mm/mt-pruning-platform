#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/i45-semantic-propagation-v1; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; B=$R/r28-flex/build/bin
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$D/i45-semantic-propagation-prepare-v1.py")" = 718771edc79ae6cf9d27dc1a2f63dd524810a57d
test "$(git hash-object "$D/i45-semantic-propagation-analyze-v1.py")" = 857c977d56a7b220d36a243487a7ef1181846a1c
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check a011fedf8d08d01786d6c4a0b99db993788c3f8b826c21569dbf6d9afd18e9f6 "$D/plan.json"
test ! -e "$O"
"$E" -I -B - "$D" "$B" <<'PY'
import pathlib,json,sys,hashlib,shutil
d,b=map(pathlib.Path,sys.argv[1:])
assert all(hashlib.sha256((b/n).read_bytes()).hexdigest()==h for n,h in json.load(open(d/"plan.json"))["runtime_hashes"].items())
assert shutil.disk_usage(d).free>=40*2**30
PY
bash "$V/lease-step.sh" r32-i45-prepare cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -I -B "$D/i45-semantic-propagation-prepare-v1.py"
sha256sum "$O/plan.json" "$O/inputs.txt" > "$O/prepare.sha256"
cat "$O/prepare.sha256"
for a in teacher fusion; do
 sha256sum -c "$O/prepare.sha256"
 case "$a" in
 teacher) M=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf; H=5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619; W=128;;
 fusion) M=$D/anchor-fusion-v1/k64-q4mp.gguf; H=a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170; W=64;;
 esac
 check "$H" "$M"
 test ! -e "$O/$a"
 bash "$V/lease-step.sh" "r32-i45-$a" gpu 15 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/capture-wave" "$M" "$W" "$O/inputs.txt" "$O/$a" on
done
sha256sum -c "$O/prepare.sha256"
bash "$V/lease-step.sh" r32-i45-analyze cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$D/i45-semantic-propagation-analyze-v1.py"
sha256sum "$O/result.json"
bash "$R/r29-depth-study-v1/lease-json-fixed-v2.sh" status
