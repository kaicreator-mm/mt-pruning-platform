#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; C=$D/i19-three-layer-k64-v1; M=$C/k64-q4mp.gguf
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$R/r31-k64-small-v1/flores-zhmy200.json"
check 5faf17bf38f996faf2a3fd4572ed9ea6d8a056373f497cc338018b4749deaf1e "$D/i01-source-target-v1/development.json"
modelhash=$("$E" -I -B - "$C/receipt.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]));assert r["status"]=="COMPLETE_I19_PHYSICAL_CANDIDATE" and r["patched_tensors"]==15 and r["untouched_tensors"]==751 and r["changed_slots"]==88 and r["bytes"]==11294002976
assert r["i18_sha256"]=="6be51907d92ee968879ee5b6c38bfaf46b0ebe531dc074b110e8adb56937780f"
print(r["model_sha256"])
PY
)
check "$modelhash" "$M"
O=$D/i20-three-layer-eval-v1; mkdir "$O"
"$E" -I -B "$V/make-eval-plan.py" "$O/dev-plan.json" r32-i20-three-layer-dev16-v1 "$D/i01-source-target-v1/development.json" --note "I20 fixed three-layer candidate, historical exact Fusion baseline reused" --model "three=$M"
"$E" -I -B "$V/make-eval-plan.py" "$O/native-plan.json" r32-i20-three-layer-native200-v1 "$R/r31-k64-small-v1/flores-zhmy200.json" --note "I20 fixed three-layer candidate exposed native200, historical exact Fusion baseline reused; not independent qualification" --model "three=$M"
for panel in dev native; do
 case "$panel" in dev) unit=r32-i20-three-layer-dev16-v1;; native) unit=r32-i20-three-layer-native200-v1;; esac
 h=$(sha256sum "$O/$panel-plan.json"|cut -d" " -f1)
 rc=75
 for i in 1 2 3; do
  test ! -e "$R/$unit"
  if bash "$V/lease-step.sh" "$unit" gpu 35 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/$panel-plan.json" "$h"; then rc=0; break; else rc=$?; fi
  test "$rc" -eq 75 || exit "$rc"; sleep 30
 done
 test "$rc" -eq 0
 test -s "$R/$unit/complete.json"
 sha256sum "$R/$unit/result.json"
done
