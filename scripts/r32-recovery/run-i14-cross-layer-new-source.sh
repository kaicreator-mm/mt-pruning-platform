#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/i14-cross-layer-new-source-v1; I=$D/i13-cross-layer-v1; J=$D/i12-expert-swap-v1; B=$R/r28-flex/build/bin; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; M=$D/anchor-fusion-v1/k64-q4mp.gguf; T=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 249ccb7ff79ea3243fb60dcb993f1eec33e00e87d698e58f4c789f81d8a59104 "$O/plan.json"
check 265ac4f6ef8c38f8ca03a04d4cf1f594277e7f02aa9cadba371980bef05a7ba6 "$D/i14-cross-layer-new-source.py"
check ce81ab70ddb329a6db7b6479bb1ccdb6b38f58ec10b35beafb25dd9cf465c507 "$O/inputs.txt"
check 903cd89d335000f6039817dc2e72ad5f06f394b7828f9264d62b9599effc9fe0 "$O/teacher-inputs.txt"
check ed6fab348c4b837b52f613c283ebe59155effb3a893a541eac6908c9cddf2a82 "$D/i13-cross-layer"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check 5f5ea529821a5750fcf8eab11a0c21024b88ab9eb8356ad4c873466ae1f45f64 "$I/expert40.bin"
check 7120613a453ca69a05a952631732fb5c937cf1c8470e2220407857a6dad48bea "$J/expert.bin"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
check 5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619 "$T"
"$E" -I -B - "$D" "$B" <<'PY'
import json,sys,pathlib,hashlib
d,b=map(pathlib.Path,sys.argv[1:])
for n,h in json.loads((d/"plan.json").read_text())["runtime_hashes"].items(): assert hashlib.sha256((b/n).read_bytes()).hexdigest()==h,n
PY
for arm in teacher off raw; do
 case "$arm" in
 teacher) args=("$D/capture-wave" "$T" 128 "$O/teacher-inputs.txt" "$O/teacher" on);;
 off) args=("$D/capture-wave" "$M" 64 "$O/teacher-inputs.txt" "$O/off" off);;
 raw) args=("$D/i13-cross-layer" "$M" "$I/expert40.bin" "$J/expert.bin" "$O/inputs.txt" "$O/raw" "$B/libllama.so");;
 esac
 rc=75
 for i in 1 2 3; do
  test ! -e "$O/$arm"
  if bash "$V/lease-step.sh" "r32-i14-$arm-$i" gpu 10 --hold-akg-lock -- /usr/bin/env LD_LIBRARY_PATH="$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0 "${args[@]}"; then rc=0; break; else rc=$?; fi
  test "$rc" -eq 75 || exit "$rc"; sleep 30
 done
 test "$rc" -eq 0
done
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 "$E" -I -B "$D/i14-cross-layer-new-source.py" analyze
