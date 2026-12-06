#!/bin/bash
# Run only after BOTH training arms succeed. No native200 automatic promotion.
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; W=$D/i54-functional-composition-v1
P=$R/r29-k64-qlora-feas-v1/venv/bin/python; E=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$D/i54-matched-export.py")" = d267c9fb8175ddce032d8647a106ad1e4c41e433
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 8138e8cce39314ffbfe7d3f0c79f515e22a7760270e00f5fdde6c9140a15eaea "$W/train.json"
check 4f0ce89ffa1121f62aa89271a85c69ff7f43c206040af8176c1dd8c84545d7cb "$W/panel.json"
for arm in precision ordinary; do
 test -s "$W/$arm/result.json"; test -s "$W/$arm/step-000008.pt"
 test "$(systemctl --user show "r32-i54-train-$arm.service" -p ActiveState --value)" = inactive
 test "$(systemctl --user show "r32-i54-train-$arm.service" -p Result --value)" = success
 test ! -e "$W/$arm/k64-q4mp.gguf"
done
test "$(df -Pk "$D" | awk 'NR==2{print $4}')" -ge 41943040
for arm in precision ordinary; do
 bash "$V/lease-step.sh" "r32-i54-export-$arm" cpu 35 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$P" -I -B "$D/i54-matched-export.py" "$arm"
 test -s "$W/$arm/export-result.json"; sha256sum "$W/$arm/export-result.json"
done
plan=$W/eval-plan.json; unit=r32-i54-held-retention-v1
test ! -e "$plan"; test ! -e "$R/$unit"
bash "$V/lease-step.sh" "$unit-plan" cpu 15 -- "$E" -I -B "$V/make-eval-plan.py" "$plan" "$unit" "$W/panel.json" --note "I54 precision composition vs ordinary failure composition, 8 held/12 retention; historical TRAIN research only" --model "precision=$W/precision/k64-q4mp.gguf" --model "ordinary=$W/ordinary/k64-q4mp.gguf"
"$E" -I -B - "$W" "$plan" <<'PY'
import pathlib,json,sys
w,p=map(pathlib.Path,sys.argv[1:]);d=json.loads(p.read_text())
assert {m['name'] for m in d['models']}=={'precision','ordinary'} and d['rows']==20 and d['max_requests']==44
for m in d['models']:
 r=json.loads((w/m['name']/'export-result.json').read_text())
 assert r['status']=='ACTUAL_I54_MATCHED_ARM_EXPORT' and m['sha256']==r['output_sha256'] and r['untouched']==430 and r['targets']==336
PY
h=$(sha256sum "$plan"|cut -d' ' -f1)
bash "$V/lease-step.sh" "$unit" gpu 25 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$plan" "$h"
test -s "$R/$unit/complete.json"; sha256sum "$R/$unit/result.json"
