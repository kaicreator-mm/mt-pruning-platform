#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
V=$R/r30-k64-distill-v2
P=$R/r29-k64-qlora-feas-v1/venv/bin/python
E=$HOME/miniconda3/envs/mt-pruning/bin/python
O=$D/i09-difference-only-v1
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 9f30313c3b781367c978479fd59caf4573fec7b3e0e05870c7616e4174fa148e "$D/i09-difference-export.py"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$R/r31-k64-small-v1/flores-zhmy200.json"
check 5faf17bf38f996faf2a3fd4572ed9ea6d8a056373f497cc338018b4749deaf1e "$D/i01-source-target-v1/development.json"
check ef9f6fdcb0a70f179aedf094fb857d7c5ba42c56f661de026143280a3b5961ff "$D/i03-task-path-v1/plan.json"
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
test ! -e "$O"
test "$(df -Pk "$D" | awk 'NR==2{print $4}')" -ge 20971520
# One new model; preserve originals. CPU export uses the shared resource contract.
bash "$V/lease-step.sh" r32-i09-difference-export-v1 cpu 15 -- "$P" -I -B "$D/i09-difference-export.py"
M=$O/k64-q4mp.gguf
H=$("$E" -I -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["output_sha256"])' "$O/export-result.json")
check "$H" "$M"
"$E" -I -B "$V/make-eval-plan.py" "$O/native-plan.json" r32-i09-native200-v1 "$R/r31-k64-small-v1/flores-zhmy200.json" --note "I09 one fixed differential-only arm; reuse three exact I06 arms; exposed development, not formal quality" --model "difference=$M"
"$E" -I -B "$V/make-eval-plan.py" "$O/dev-plan.json" r32-i09-dev16-v1 "$D/i01-source-target-v1/development.json" --note "I09 one fixed differential-only arm; reuse three exact I06 arms; source-disjoint pilot, not independent gold" --model "difference=$M"
for panel in native dev; do
 case "$panel" in native) unit=r32-i09-native200-v1;; dev) unit=r32-i09-dev16-v1;; esac
 h=$(sha256sum "$O/$panel-plan.json"|cut -d" " -f1)
 rc=75
 for i in 1 2 3; do
  test ! -e "$R/$unit"
  if bash "$V/lease-step.sh" "$unit" gpu 25 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/$panel-plan.json" "$h"; then rc=0; break; else rc=$?; fi
  test "$rc" -eq 75 || exit "$rc"; sleep 30
 done
 test "$rc" -eq 0
 test -s "$R/$unit/complete.json"
 sha256sum "$R/$unit/result.json"
done
# Only the missing factorial cell needs path capture.
"$E" -I -B - "$D/i03-task-path-v1" <<'PY'
import pathlib,json,hashlib,sys
p=pathlib.Path(sys.argv[1]);x=json.loads((p/"plan.json").read_text());assert hashlib.sha256((p/"inputs.txt").read_bytes()).hexdigest()==x["input_sha256"] and len(x["rows"])==8
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
rc=75
for i in 1 2 3; do
 test ! -e "$O/difference"
 if bash "$V/lease-step.sh" "r32-i09-path-$i" gpu 15 --hold-akg-lock -- "$D/capture-wave" "$M" 64 "$D/i03-task-path-v1/inputs.txt" "$O/difference" off >>"$O/difference.log" 2>&1; then rc=0; break; else rc=$?; fi
 test "$rc" -eq 75 || exit "$rc"; sleep 30
done
test "$rc" -eq 0
test "$(find "$O/difference" -name '*.bin' | wc -l)" -eq 8
