#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/ngram-memory-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 7ae5e1e7f698a2c59956c96d294b9dc228600bc6926383998a5f4927c7a1d97c "$D/ngram-memory-pilot.py"
check d143d052eb6f191d4eff05b2a290b127d12975ae5763a13687d312750a53bddc "$O/plan.json"
check 9e9116cc37962d1b1949a3c3e9215ebe47feb314d44cf48699dcc316cee72edb "$O/inputs.txt"
check f1a9203defa50bdecb17314c2829ebdafb24e9fce368dd69aff3ceeb925f7499 "$O/offline.json"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
T=$R/r30-fast-teacher-v1/k128-q4_k_m.gguf; F=$D/anchor-fusion-v1/k64-q4mp.gguf
check 5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619 "$T"
check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$F"
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
for arm in teacher fusion; do
 case "$arm" in teacher) M=$T; W=128;; fusion) M=$F; W=64;; esac
 bash "$V/lease-step.sh" "r32-ngram-memory-v1-$arm" gpu 35 --hold-akg-lock -- "$D/capture-wave" "$M" "$W" "$O/inputs.txt" "$O/$arm" off >"$O/$arm.log" 2>&1
done
"$P" -I -B "$D/ngram-memory-pilot.py" analyze
echo NGRAM_MEMORY_COMPLETE
