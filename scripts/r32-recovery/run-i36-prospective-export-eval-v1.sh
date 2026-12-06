#!/bin/bash
# I36 terminal training verification, CPU exports, then bounded actual comparison.
# Do not dispatch until both training arms have terminal success. Broader native/dev
# evaluation remains conditional on targeted held-transfer and retention review.
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
V=$R/r30-k64-distill-v2
W=$D/i36-prospective-recovery-v1
P=$R/r29-k64-qlora-feas-v1/venv/bin/python
E=$HOME/miniconda3/envs/mt-pruning/bin/python
X=$D/i36-matched-prospective-export-v1.py
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 631a25e4d0631235c635333c99738e878f46c1dc2a72f35f027293869970632f "$W/panel.json"
check f2c7d63ef1af8ae52447e4258cbf59debd1ae31caac9c6f38a78f93d00ab65ad "$W/baseline-readback.json"
check 07df31129aca6ae88dcc90c644ee36334cc28f6da542d49f1d6697ca335cdb45 "$D/i25-matched-first-v1/evaluation/targeted-panel.json"
for arm in ce contrast; do
 test -s "$W/$arm/result.json"
 test -s "$W/$arm/step-000009.pt"
 test "$(systemctl --user show "r32-i36-prospective-$arm.service" -p ActiveState --value)" = inactive
 test "$(systemctl --user show "r32-i36-prospective-$arm.service" -p Result --value)" = success
 test ! -e "$W/$arm/k64-q4mp.gguf"
done
test "$(df -Pk "$D" | awk 'NR==2{print $4}')" -ge 41943040
for arm in ce contrast; do
 bash "$V/lease-step.sh" "r32-i36-export-$arm" cpu 35 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$P" -I -B "$X" "$arm"
 test -s "$W/$arm/export-result.json"
 sha256sum "$W/$arm/export-result.json"
done
# New panel: fit/hold/replay (fit and replay are not independent). Prior targeted
# panel: additional held retention/failure evidence, excluded from I36 training.
for name in prospective historical; do
 case "$name" in
 prospective) panel=$W/panel.json; unit=r32-i36-prospective-eval-v1;;
 historical) panel=$D/i25-matched-first-v1/evaluation/targeted-panel.json; unit=r32-i36-historical-eval-v1;;
 esac
 plan=$W/$name-eval-plan.json
 test ! -e "$plan"; test ! -e "$R/$unit"
 bash "$V/lease-step.sh" "$unit-plan" cpu 15 -- "$E" -I -B "$V/make-eval-plan.py" "$plan" "$unit" "$panel" --note "I36 matched candidate free generation; historical Fusion reused; not release qualification" --model "ce=$W/ce/k64-q4mp.gguf" --model "contrast=$W/contrast/k64-q4mp.gguf"
 "$E" -I -B - "$W" "$plan" <<'PY'
import pathlib,json,sys
w,p=map(pathlib.Path,sys.argv[1:]);d=json.loads(p.read_text())
assert {m["name"] for m in d["models"]}=={"ce","contrast"}
for m in d["models"]:
 r=json.loads((w/m["name"]/"export-result.json").read_text())
 assert r["status"]=="ACTUAL_I36_MATCHED_ARM_EXPORT" and m["sha256"]==r["output_sha256"] and r["untouched"]==430 and r["targets"]==336
PY
 h=$(sha256sum "$plan"|cut -d' ' -f1)
 bash "$V/lease-step.sh" "$unit" gpu 35 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$plan" "$h"
 test -s "$R/$unit/complete.json"
 sha256sum "$R/$unit/result.json"
done
