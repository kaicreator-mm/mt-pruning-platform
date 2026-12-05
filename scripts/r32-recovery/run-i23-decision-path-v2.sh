#!/bin/bash
# I23 V2 baseline only. Requires separately approved deployment of pinned
# manifest/scorer/controller. No install, upload, lease modification, or retry.
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
O=$D/i23-decision-path-v2
V=$R/r30-k64-distill-v2
E=$HOME/miniconda3/envs/mt-pruning/bin/python
B=$R/r28-flex/build/bin
S=$D/i23-decision-path-v2.py
M=$D/i23-decision-source-manifest-v2.json
T=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf
F=$D/anchor-fusion-v1/k64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$S")" = 8239a2f5f42ebc0e511e8c7bae2a868527af83c9
test "$(git hash-object "$M")" = 3c0a7012bcd8d8dfe1c404f57a22632b01fce477
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check a011fedf8d08d01786d6c4a0b99db993788c3f8b826c21569dbf6d9afd18e9f6 "$D/plan.json"
# Internal phase runs under the existing CPU lease; no alternate execution path.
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
  "$E" -I -B "$S" prepare "$M"
  sha256sum "$O/plan.json" "$O/inputs.txt" > "$O/prepare.sha256"
  exit 0
fi
test "$#" -eq 0
test ! -e "$O"
# All stages use the established shared lease. Stop on any failure or refusal.
bash "$V/lease-step.sh" r32-i23-v2-prepare cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /bin/bash "$0" prepare
sha256sum -c "$O/prepare.sha256"
for arm in teacher fusion; do
  case "$arm" in
    teacher) model=$T; width=128;;
    fusion) model=$F; width=64;;
  esac
  test ! -e "$O/$arm"
  bash "$V/lease-step.sh" "r32-i23-v2-$arm" gpu 25 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "$D/capture-wave" "$model" "$width" "$O/inputs.txt" "$O/$arm" off
  for i in $(seq 0 31); do test -s "$O/$arm/$i-0.bin"; done
  test "$(find "$O/$arm" -maxdepth 1 -name '*.bin' -type f | wc -l)" -eq 32
  sha256sum "$O/$arm/"*-0.bin > "$O/$arm.sha256"
done
sha256sum -c "$O/prepare.sha256" "$O/teacher.sha256" "$O/fusion.sha256"
bash "$V/lease-step.sh" r32-i23-v2-analyze cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$S" analyze
"$E" -I -B - "$O" <<'PY'
import pathlib,json,hashlib,sys
o=pathlib.Path(sys.argv[1]);r=json.loads((o/"result.json").read_text())
assert r["status"]=="ACTUAL_I23_FACT_ALIGNED_DECISION_PATH_BASELINE_V2"
assert len(r["rows"])==16 and len(r["files"])==64
assert r["plan_sha256"]==hashlib.sha256((o/"plan.json").read_bytes()).hexdigest()
# The scorer has already verified every raw file and common-prefix guard.
print("I23_ACTUAL_RESULT",hashlib.sha256((o/"result.json").read_bytes()).hexdigest(),flush=True)
PY
