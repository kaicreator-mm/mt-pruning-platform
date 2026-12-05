#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/i04-matched-path-v2; V=$R/r30-k64-distill-v2
P=$HOME/miniconda3/envs/mt-pruning/bin/python; TP=$R/r29-k64-qlora-feas-v1/venv/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check be4af1f7de320b8cea8168ba0fd3ac3f686fc7d7d097eeaa43ba2d7e26835a2b "$O/plan.json"
check 71dd584f735a485ad737499781e497836e31fd527a31fdef6a871ec67619380c "$D/i05-export-arm-v2.py"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 5faf17bf38f996faf2a3fd4572ed9ea6d8a056373f497cc338018b4749deaf1e "$D/i01-source-target-v1/development.json"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$R/r31-k64-small-v1/flores-zhmy200.json"
# Wait for the already-running bounded training service, not indefinite polling.
for i in $(seq 1 160); do
 if ! systemctl --user is-active --quiet mt-r32-i05-matched-path-controller-v2; then break; fi
 sleep 15
done
! systemctl --user is-active --quiet mt-r32-i05-matched-path-controller-v2
test -f "$O/complete.json"
# Both terminal receipts and all 18 steps/ckpt hashes checked inside each export.
for arm in ce ce_path; do
 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=2 "$TP" -I -B "$D/i05-export-arm-v2.py" "$arm"
done
"$P" -I -B - "$O" <<'PY'
import pathlib,json,sys,hashlib
o=pathlib.Path(sys.argv[1]);c=json.loads((o/"complete.json").read_text())
for arm in ("ce","ce_path"):
 r=json.loads((o/arm/"export-result.json").read_text())
 assert r["status"]=="ACTUAL_I05_MATCHED_PATH_EXPORT" and r["arm"]==arm and r["plan_sha256"]==c["plan_sha256"] and r["checkpoint_sha256"]==c["arms"][arm]["checkpoint_sha256"] and r["targets"]==336 and r["untouched"]==430 and r["changed_elements"]>0
PY
echo I05_BOTH_EXPORTS_COMPLETE
"$P" -I -B "$V/make-eval-plan.py" "$O/dev-plan.json" r32-i06-path-dev16-v2 "$D/i01-source-target-v1/development.json" --note "I06 fixed 16 source groups not used in pilot training. Fusion and two matched arms. Reference not independent gold." --model "fusion=$D/anchor-fusion-v1/k64-q4mp.gguf" --model "ce=$O/ce/k64-q4mp.gguf" --model "ce_path=$O/ce_path/k64-q4mp.gguf"
"$P" -I -B "$V/make-eval-plan.py" "$O/native-plan.json" r32-i06-path-native200-v2 "$R/r31-k64-small-v1/flores-zhmy200.json" --note "I06 same fixed native200, two new arms; reuse already verified Fusion historical requests, no incumbent rerun, not formal qualification" --model "ce=$O/ce/k64-q4mp.gguf" --model "ce_path=$O/ce_path/k64-q4mp.gguf"
# Bound each actual GPU wave; never bypass another project's lease.
eval_once(){
 local name="$1" plan="$2" minutes="$3" ph rc
 ph=$(sha256sum "$plan"|cut -d" " -f1)
 for attempt in 1 2 3; do
  test ! -e "$R/$name"
  if bash "$V/lease-step.sh" "$name" gpu "$minutes" --hold-akg-lock -- "$P" -I -B "$V/evaluate-models.py" "$plan" "$ph"; then return 0; else rc=$?; fi
  test "$rc" -eq 75 || return "$rc"; sleep 30
 done
 return 75
}
eval_once r32-i06-path-dev16-v2 "$O/dev-plan.json" 15
eval_once r32-i06-path-native200-v2 "$O/native-plan.json" 45
echo I06_RAW_EVALUATION_COMPLETE_NOT_PROMOTION
