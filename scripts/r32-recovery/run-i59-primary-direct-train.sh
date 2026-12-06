#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; W=$D/i58-primary-cohort-v1; O=$D/i59-primary-direct-v1; P=$R/r29-k64-qlora-feas-v1/venv/bin/python
test "$(git hash-object "$D/i59-primary-direct-train.py")" = e648f42c900520e9104436a6a0c219c7a1eaf905
test "$(sha256sum "$W/training-plan.json"|cut -d' ' -f1)" = 592708ab97a06cad5b3eb6381396a880653fe62ae55509f2ef7db812a4ef890a
test "$(sha256sum "$V/lease-step.sh"|cut -d' ' -f1)" = 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a
test ! -e "$O"
bash "$V/lease-step.sh" r32-i59-primary-direct-v1 gpu 35 --hold-akg-lock -- /usr/bin/env OMP_NUM_THREADS=4 "$P" -I -B "$D/i59-primary-direct-train.py"
test -s "$O/result.json"; sha256sum "$O/result.json"
