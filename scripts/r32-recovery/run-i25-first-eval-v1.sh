#!/bin/bash
# I25 bounded actual free-generation comparison; existing Fusion outputs reused.
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
V=$R/r30-k64-distill-v2
W=$D/i25-matched-first-v1
O=$W/evaluation
E=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$R/r31-k64-small-v1/flores-zhmy200.json"
check 5faf17bf38f996faf2a3fd4572ed9ea6d8a056373f497cc338018b4749deaf1e "$D/i01-source-target-v1/development.json"
check 07df31129aca6ae88dcc90c644ee36334cc28f6da542d49f1d6697ca335cdb45 "$O/targeted-panel.json"
check de09bd177cfbddd538db29a0f00b2d8979baeb967b1067d4884ab68f7aa9d045 "$O/targeted-fusion-baseline.json"
test "$(git hash-object "$D/i25-matched-first-paired-analysis-v1.py")" = b844d617727c717ac827b659ed995e65bb6c51dc
for arm in ce first; do
 test "$(systemctl --user show r32-i25-export-$arm.service -p ActiveState --value)" = inactive
 test "$(systemctl --user show r32-i25-export-$arm.service -p Result --value)" = success
 test -s "$W/$arm/export-result.json"
done
"$E" -I -B - "$W" <<'PY'
import pathlib,json,sys
w=pathlib.Path(sys.argv[1])
for arm in ("ce","first"):
 r=json.loads((w/arm/"export-result.json").read_text())
 assert r["status"]=="ACTUAL_I25_MATCHED_ARM_EXPORT" and r["arm"]==arm and r["targets"]==336 and r["untouched"]==430 and r["changed_elements"]>0
 assert r["anchor_sha256"]=="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
PY
for panel in targeted dev native; do
 case "$panel" in
  targeted) unit=r32-i25-first-targeted20-v1; input=$O/targeted-panel.json;;
  dev) unit=r32-i25-first-dev16-v1; input=$D/i01-source-target-v1/development.json;;
  native) unit=r32-i25-first-native200-v1; input=$R/r31-k64-small-v1/flores-zhmy200.json;;
 esac
 test ! -e "$O/$panel-plan.json"
 test ! -e "$R/$unit"
 bash "$V/lease-step.sh" "$unit-plan" cpu 15 -- "$E" -I -B "$V/make-eval-plan.py" "$O/$panel-plan.json" "$unit" "$input" --note "I25 $panel research comparison, historical exact Fusion reused, not release qualification" --model "ce=$W/ce/k64-q4mp.gguf" --model "first=$W/first/k64-q4mp.gguf"
 "$E" -I -B - "$W" "$O/$panel-plan.json" <<'PY'
import pathlib,json,sys
w,p=map(pathlib.Path,sys.argv[1:])
d=json.loads(p.read_text())
assert {m["name"] for m in d["models"]}=={"ce","first"}
for m in d["models"]:
 r=json.loads((w/m["name"]/"export-result.json").read_text())
 assert m["sha256"]==r["output_sha256"]
PY
 h=$(sha256sum "$O/$panel-plan.json"|cut -d' ' -f1)
 bash "$V/lease-step.sh" "$unit" gpu 35 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/$panel-plan.json" "$h"
 test -s "$R/$unit/complete.json"
 sha256sum "$R/$unit/result.json"
done
bash "$V/lease-step.sh" r32-i25-first-paired-analysis cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$E" -I -B "$D/i25-matched-first-paired-analysis-v1.py"
sha256sum "$O/paired-result.json"
