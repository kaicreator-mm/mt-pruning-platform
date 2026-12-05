#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/i03-task-path-v1; C=$D/component-intervention-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 1f5a0da8606055b916976ecf86c17f691acf874913b1b4e2a832faf09ad7d478 "$D/i03-task-path.py"
check ef9f6fdcb0a70f179aedf094fb857d7c5ba42c56f661de026143280a3b5961ff "$O/plan.json"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
"$P" -I -B - "$O" <<'PY'
import pathlib,json,hashlib,sys
p=pathlib.Path(sys.argv[1]);x=json.loads((p/"plan.json").read_text());assert hashlib.sha256((p/"inputs.txt").read_bytes()).hexdigest()==x["input_sha256"]
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
for arm in teacher 0 A F AF; do
 case "$arm" in
 teacher) M=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf; H=5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619; W=128;;
 0) M=$R/r30-distill-v3/delivery/r30-distill-v3-lr1e4-s214/k64-q4mp.gguf; H=e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956; W=64;;
 A) M=$C/attention.gguf; H=a7c03fb9217629581c59f01ae492fd1f9d40d035720011a181aa514dc37698c2; W=64;;
 F) M=$C/ffn.gguf; H=a25e442403b4bef8aba3c8605d74969384b625c4ddd40c0ae72ee0e13b2d9b5b; W=64;;
 AF) M=$D/anchor-fusion-v1/k64-q4mp.gguf; H=a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170; W=64;;
 esac
 check "$H" "$M"
 rc=75
 for attempt in 1 2 3; do
  test ! -e "$O/$arm"
  if bash "$V/lease-step.sh" "r32-i03-path-$arm-$attempt" gpu 15 --hold-akg-lock -- "$D/capture-wave" "$M" "$W" "$O/inputs.txt" "$O/$arm" off >>"$O/$arm.log" 2>&1; then rc=0; break; else rc=$?; fi
  test "$rc" -eq 75 || exit "$rc"; sleep 30
 done
 test "$rc" -eq 0
done
"$P" -I -B "$D/i03-task-path.py" analyze
