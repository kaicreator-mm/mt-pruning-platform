#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; C=$R/r33-code-v3; D=$R/r32-capability-recovery-v2; O=$R/r33-evidence-v1/d03-fact-distill-v1; V=$R/r30-k64-distill-v2; P=$R/r29-k64-qlora-feas-v1/venv/bin/python; E=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 9a4f28ae04b32674e2a163af0ff04ac1858794e09128da7022ae92138b88da1e "$O/training-plan.json"
check 939699b65c1352c72e3f30bb19898fc936fe31588c23a60664675f5d13140a9a "$O/gap-panel.json"
test "$(git hash-object "$C/r33_d03_fact_export.py")" = a624d9cfee001dc698c9ae25edc14e0d67a1a120
test "$(git hash-object "$C/r33_d03_eval.py")" = cfa3d3a46638523ee9f84612d3671b8e592964b8
test "$(git hash-object "$C/r33_d03_fact_train.py")" = 534fb9580a7f17ab3a8ba3b0db3c098283a1cf7f
test "$(git hash-object "$C/r33_evidence_import.py")" = 8c53fa7f367db55e1d1bd7bed363b3ee893cac88
# This controller must never acquire a shared lease while waiting for training.
# Local flock prevents duplicate continuations, not a substitute for the shared lease.
exec 9>"$O/continuation.lock"; flock -n 9
for a in ce fact; do test ! -e "$O/$a/k64-q4mp.gguf"; test ! -e "$O/$a/export-result.json"; done
for a in fixed dev gap; do test ! -e "$O/$a-eval-plan.json"; done
test ! -e "$O/export-complete.json";test ! -e "$O/paired-result.json"
deadline=$((SECONDS+1800))
while :; do
 state=$(systemctl --user show r33-d03-fact-distill-v1.service -p ActiveState --value)
 case "$state" in
 active|activating|deactivating) test "$SECONDS" -lt "$deadline"; sleep 15;;
 inactive) test "$(systemctl --user show r33-d03-fact-distill-v1.service -p Result --value)" = success; break;;
 *) echo "D03 optimizer not successful: $state" >&2; exit 1;;
 esac
done
test -s "$O/training-complete.json"
pin=$(sha256sum "$O/training-complete.json"|cut -d' ' -f1);echo TRAINING_TERMINAL "$pin"
bash "$V/lease-step.sh" r33-d03-paired-export cpu 20 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$P" -B "$C/r33_d03_fact_export.py" "$pin"
pin=$(sha256sum "$O/export-complete.json"|cut -d' ' -f1);echo EXPORT_TERMINAL "$pin"
bash "$V/lease-step.sh" r33-d03-eval-plans cpu 10 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" "$E" -B "$C/r33_d03_eval.py" plans "$pin"
for a in fixed dev gap; do
 case "$a" in fixed) name=r33-d03-fixed40-v1;; dev) name=r33-d03-dev32-v1;; gap) name=r33-d03-gap10-v1;; esac
 p="$O/$a-eval-plan.json"; h=$(sha256sum "$p"|cut -d' ' -f1); echo PLAN "$name" "$h"
 "$E" -I -B - "$p" "$R/$name" <<'PY'
import json,sys
assert json.load(open(sys.argv[1]))['run_root']==sys.argv[2]
PY
 bash "$V/lease-step.sh" "$name" gpu 25 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$p" "$h"
done
bash "$V/lease-step.sh" r33-d03-eval-readback cpu 10 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" "$E" -B "$C/r33_d03_eval.py" analyze
sha256sum "$O/paired-result.json"
