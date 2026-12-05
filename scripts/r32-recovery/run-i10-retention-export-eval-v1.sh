#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
V=$R/r30-k64-distill-v2
P=$R/r29-k64-qlora-feas-v1/venv/bin/python
E=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 8ed79a601b01cd34e43391ee73f439ad9a57db81380876014c85ef7516d897cd "$D/i10-retention-export-v1.py"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$R/r31-k64-small-v1/flores-zhmy200.json"
check 5faf17bf38f996faf2a3fd4572ed9ea6d8a056373f497cc338018b4749deaf1e "$D/i01-source-target-v1/development.json"
# Do not contend with training; fail closed if either arm is incomplete.
for i in $(seq 1 240); do
 if ! systemctl --user is-active --quiet mt-r32-i10-retention-train-controller-v1; then break; fi
 sleep 15
done
if systemctl --user is-active --quiet mt-r32-i10-retention-train-controller-v1; then exit 75; fi
test "$(systemctl --user show mt-r32-i10-retention-train-controller-v1 -p Result --value)" = success
test -s "$D/i10-retention-train-ce-v1/result.json"
test -s "$D/i10-retention-train-retain-v1/result.json"
test "$(df -Pk "$D" | awk 'NR==2{print $4}')" -ge 31457280
for arm in ce retain; do
  test ! -e "$D/i10-retention-train-$arm-v1/k64-q4mp.gguf"
  bash "$V/lease-step.sh" "r32-i10-retention-export-$arm-v1" cpu 15 -- "$P" -I -B "$D/i10-retention-export-v1.py" "$arm"
done
O=$D/i10-retention-evaluation-v1
mkdir "$O"
# Retain historical exact Fusion native200 outputs; evaluate two new arms only.
"$E" -I -B "$V/make-eval-plan.py" "$O/native-plan.json" r32-i10-retention-native200-v1 "$R/r31-k64-small-v1/flores-zhmy200.json" --note "I10 native200 exposed research panel, historical exact Fusion baseline reused; no formal quality qualification" --model "ce=$D/i10-retention-train-ce-v1/k64-q4mp.gguf" --model "retain=$D/i10-retention-train-retain-v1/k64-q4mp.gguf"
"$E" -I -B "$V/make-eval-plan.py" "$O/dev-plan.json" r32-i10-retention-dev16-v1 "$D/i01-source-target-v1/development.json" --note "I10 16 frozen disjoint pilot development sources; historical Fusion reused; references not independent human gold" --model "ce=$D/i10-retention-train-ce-v1/k64-q4mp.gguf" --model "retain=$D/i10-retention-train-retain-v1/k64-q4mp.gguf"
for panel in native dev; do
  case "$panel" in native) unit=r32-i10-retention-native200-v1;; dev) unit=r32-i10-retention-dev16-v1;; esac
  h=$(sha256sum "$O/$panel-plan.json"|cut -d" " -f1)
  rc=75
  for i in 1 2 3; do
    test ! -e "$R/$unit"
    if bash "$V/lease-step.sh" "$unit" gpu 35 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/$panel-plan.json" "$h"; then rc=0; break; else rc=$?; fi
    test "$rc" -eq 75 || exit "$rc"
    sleep 30
  done
  test "$rc" -eq 0
  test -s "$R/$unit/complete.json"
  sha256sum "$R/$unit/result.json"
done
