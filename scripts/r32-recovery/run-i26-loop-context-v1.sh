#!/bin/bash
# I26 two recurrent failure sources, six diagnostic-only contexts.
# Requires permitted deployment. No install, lease changes, retries or training.
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
O=$D/i26-loop-context-v1
V=$R/r30-k64-distill-v2
E=$HOME/miniconda3/envs/mt-pruning/bin/python
B=$R/r28-flex/build/bin
S=$D/i26-loop-context.py
C=$D/i25-matched-first-v1/ce/k64-q4mp.gguf
A=$D/i25-matched-first-v1/first/k64-q4mp.gguf
F=$D/anchor-fusion-v1/k64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$S")" = 7ce2abc4e596bec6db039edade1a195bd6dcbbed
check dba5bf80c788ccb8c3fdb6f2a922da5e0e234b681cd9fb542d8d2b85cc5165b0 "$D/i24-span.py"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check a011fedf8d08d01786d6c4a0b99db993788c3f8b826c21569dbf6d9afd18e9f6 "$D/plan.json"
if [[ ${1:-} == prepare ]]; then
  test ! -e "$O"
  "$E" -I -B - "$D" "$B" <<'PY'
import json,sys,pathlib,hashlib,shutil
d,b=map(pathlib.Path,sys.argv[1:])
for n,h in json.loads((d/"plan.json").read_text())["runtime_hashes"].items():
    assert hashlib.sha256((b/n).read_bytes()).hexdigest()==h,n
assert shutil.disk_usage(d).free >= 40*2**30,"insufficient disk headroom"
PY
  check be7c36121e09c44f6cd1c68b24ff15ecb41b6acfb9a60eefda358b0968bc6bf7 "$C"
  check a63326b07758ee4bdca6944e10ce0776908c3dd1d5d9ba06a721ae8d89eb3e11 "$A"
  check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$F"
  "$E" -I -B "$S" prepare "$O"
  sha256sum "$O/plan.json" "$O/inputs.txt" > "$O/prepare.sha256"
  exit 0
fi
test "$#" -eq 0
test ! -e "$O"
bash "$V/lease-step.sh" r32-i26-loop-prepare cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /bin/bash "$0" prepare
sha256sum -c "$O/prepare.sha256"
for arm in fusion ce first; do
  case "$arm" in
    ce) model=$C; width=64;;
    first) model=$A; width=64;;
    fusion) model=$F; width=64;;
  esac
  test ! -e "$O/$arm"
  bash "$V/lease-step.sh" "r32-i26-loop-$arm" gpu 25 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/capture-wave" "$model" "$width" "$O/inputs.txt" "$O/$arm" off
  for i in $(seq 0 5); do test -s "$O/$arm/$i-0.bin"; done
  test "$(find "$O/$arm" -maxdepth 1 -name '*.bin' -type f | wc -l)" -eq 6
  sha256sum "$O/$arm/"*-0.bin > "$O/$arm.sha256"
done
sha256sum -c "$O/prepare.sha256" "$O/fusion.sha256" "$O/ce.sha256" "$O/first.sha256"
bash "$V/lease-step.sh" r32-i26-loop-analyze cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$S" analyze "$O"
"$E" -I -B - "$O" <<'PY'
import pathlib,json,hashlib,sys
o=pathlib.Path(sys.argv[1]);r=json.loads((o/"result.json").read_text())
assert r["status"]=="I26_ACTUAL_LOOP_CONTEXT_DIAGNOSTIC"
assert len(r["rows"])==6 and len(r["files"])==18
assert r["plan_sha256"]==hashlib.sha256((o/"plan.json").read_bytes()).hexdigest()
print("I26_CONTEXT_ACTUAL_RESULT",hashlib.sha256((o/"result.json").read_bytes()).hexdigest(),flush=True)
PY
