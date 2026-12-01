#!/usr/bin/env bash
# GPU stage 1 after the mixed-precision builds (GPU work first; byte-level
# provenance checks last, they are CPU-only):
#  1) K128 Q4_K_M hybrid profiles (n-cpu-moe 24/18/14) on the frozen 78-request
#     FLORES dev panel: VRAM, speed, and rows for agreement with pinned K128 F16;
#  2) the 8-step low-LR arms exported in mixed precision, vs MP control and
#     pure-Q4 control, on ALT dev42 and the FLORES panel (noise-hypothesis check);
#  3) provenance of the q4mp exports (verify-mp.py).
set -uo pipefail
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;MP=$D/mp;FT=$R/r30-fast-teacher-v1;V3=$R/r30-distill-v3
EPY=/home/cc/miniconda3/envs/mt-pruning/bin/python;TPY=$R/r29-k64-qlora-feas-v1/venv/bin/python;LS=$D/lease-step.sh
P78=/opt/mt-pruning/r27-direct-dev156-v1/panel.json
exec >>"$V3/stage1.log" 2>&1
echo "STAGE1_START $(date -u +%FT%TZ)"
[[ -e $V3/stage1.done ]]&&{ echo ALREADY_DONE;exit 3; }
mkdir -p "$V3/plans"
[[ -e $V3/panels/alt-dev42.json ]]||$EPY -I -B "$D/make-panels.py" "$V3/panels"||exit $?
evalrun(){ # plan run maxmin
  local plan=$1 run=$2 maxmin=$3 sha;sha=$(sha256sum "$plan"|cut -d' ' -f1)
  bash "$LS" "$run" gpu "$maxmin" --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$plan" "$sha"
}
[[ -e $V3/r30-fastteacher-p78-v1/result.json ]]||{
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/fastteacher-p78.json" r30-fastteacher-p78-v1 "$P78" --note "K128 Q4_K_M hybrid CPU/GPU profiles; agreement with pinned K128 F16 panel78 rows scored offline" \
    --model "k128q4-n24=$FT/k128-q4_k_m.gguf,n_cpu_moe=24" --model "k128q4-n18=$FT/k128-q4_k_m.gguf,n_cpu_moe=18" --model "k128q4-n14=$FT/k128-q4_k_m.gguf,n_cpu_moe=14"||exit $?
  evalrun "$V3/plans/fastteacher-p78.json" r30-fastteacher-p78-v1 45||exit $?
}
COMMON=(--model "K64_base_mp=$MP/robust64-q4mp.gguf" --model "K64_teacher8_mp=$MP/teacher-q4mp.gguf" --model "K64_reference8_mp=$MP/reference-q4mp.gguf" --model "K64_base_q4=$R/r28-candidates/robust64-q4_k_m.gguf")
[[ -e $V3/r30-mp-dev42-v1/result.json ]]||{
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/mp-dev42.json" r30-mp-dev42-v1 "$V3/panels/alt-dev42.json" --note "8-step LR2e-5 arms in mixed precision vs MP control and pure-Q4 control" "${COMMON[@]}"||exit $?
  evalrun "$V3/plans/mp-dev42.json" r30-mp-dev42-v1 30||exit $?
}
[[ -e $V3/r30-mp-p78-v1/result.json ]]||{
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/mp-p78.json" r30-mp-p78-v1 "$P78" --note "8-step LR2e-5 arms in mixed precision vs MP control and pure-Q4 control" "${COMMON[@]}"||exit $?
  evalrun "$V3/plans/mp-p78.json" r30-mp-p78-v1 45||exit $?
}
for arm in teacher reference;do
  [[ -e $MP/verify-$arm.json ]]||$TPY -I -B "$D/verify-mp.py" "$MP/robust64-q4mp.gguf" "$MP/$arm-q4mp.gguf" "$D/delivery/$arm/k64-distill-f16.gguf" "$MP/verify-$arm.json"||exit $?
done
date -u +%FT%TZ >"$V3/stage1.done";echo "STAGE1_COMPLETE $(date -u +%FT%TZ)"
