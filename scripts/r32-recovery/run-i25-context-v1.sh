#!/bin/bash
# I25 eight source-distinct student-context diagnostic only.
# Requires permitted deployment. No install, lease changes, retries or training.
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
O=$D/i25-context-v1
V=$R/r30-k64-distill-v2
E=$HOME/miniconda3/envs/mt-pruning/bin/python
B=$R/r28-flex/build/bin
S=$D/i25-context.py
M=$D/i25-context-plan-v1.json
T=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf
F=$D/anchor-fusion-v1/k64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$S")" = defd1775944bcd3a285de402daeb1718e9b1daa5
test "$(git hash-object "$M")" = 289d298b0ffd876b0634a31b27291f69b3e6c5f0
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
  check 5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619 "$T"
  check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$F"
  "$E" -I -B "$S" prepare "$M" "$O"
  sha256sum "$O/plan.json" "$O/inputs.txt" > "$O/prepare.sha256"
  exit 0
fi
test "$#" -eq 0
test ! -e "$O"
bash "$V/lease-step.sh" r32-i25-context-prepare cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /bin/bash "$0" prepare
sha256sum -c "$O/prepare.sha256"
for arm in teacher fusion; do
  case "$arm" in
    teacher) model=$T; width=128;;
    fusion) model=$F; width=64;;
  esac
  test ! -e "$O/$arm"
  bash "$V/lease-step.sh" "r32-i25-context-$arm" gpu 25 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/capture-wave" "$model" "$width" "$O/inputs.txt" "$O/$arm" off
  for i in $(seq 0 15); do test -s "$O/$arm/$i-0.bin"; done
  test "$(find "$O/$arm" -maxdepth 1 -name '*.bin' -type f | wc -l)" -eq 16
  sha256sum "$O/$arm/"*-0.bin > "$O/$arm.sha256"
done
sha256sum -c "$O/prepare.sha256" "$O/teacher.sha256" "$O/fusion.sha256"
bash "$V/lease-step.sh" r32-i25-context-analyze cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$S" analyze "$O"
"$E" -I -B - "$O" <<'PY'
import pathlib,json,hashlib,sys
o=pathlib.Path(sys.argv[1]);r=json.loads((o/"result.json").read_text())
assert r["status"]=="I25_ACTUAL_SOURCE_DISTINCT_CONTEXT_DIAGNOSTIC"
assert len(r["rows"])==8 and len(r["files"])==32
assert r["plan_sha256"]==hashlib.sha256((o/"plan.json").read_bytes()).hexdigest()
print("I25_CONTEXT_ACTUAL_RESULT",hashlib.sha256((o/"result.json").read_bytes()).hexdigest(),flush=True)
PY
