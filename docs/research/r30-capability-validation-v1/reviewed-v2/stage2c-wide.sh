#!/usr/bin/env bash
# GPU stage 2c: confirmation on the 600-row public FLORES-dev panel for the
# checkpoints selected on dev42+panel78, together with the K128 (fast Q4
# profile) and K96 swap8 Q4 references; then the same candidates on the
# three-teacher source panel (prompts only, agreement vs K128, no reference).
# Usage: stage2c-wide.sh <n_cpu_moe> "<name=path[,opts]> <name=path[,opts]> ..."
set -uo pipefail
N=$1;shift
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;FT=$R/r30-fast-teacher-v1;V3=$R/r30-distill-v3
EPY=/home/cc/miniconda3/envs/mt-pruning/bin/python;LS=$D/lease-step.sh
exec >>"$V3/stage2c.log" 2>&1
echo "STAGE2C_START $(date -u +%FT%TZ) models: $*"
evalrun(){ local panel=$1 name=$2 maxmin=$3 note=$4;shift 4;local sha
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/$name.json" "$name" "$panel" --note "$note" "$@"||return $?
  sha=$(sha256sum "$V3/plans/$name.json"|cut -d' ' -f1)
  bash "$LS" "$name" gpu "$maxmin" --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$V3/plans/$name.json" "$sha"
}
if [[ ! -e $V3/r30-wide-fd600-v1/result.json ]];then
  M=(--model "K64_rlr1e4_s54_mp=$R/r30-distill-v3/delivery/r30-distill-v3-rlr1e4-s54/k64-q4mp.gguf")   # best small-panel router checkpoint (half epoch)
  for spec in "$@";do [[ ${spec%%=*} == K64_rlr1e4_s54_mp ]]||M+=(--model "$spec");done   # unique model names
  evalrun "$V3/panels/flores-dev600.json" r30-wide-fd600-v1 170 "600-row public FLORES dev panel: selected candidates + K128 fast Q4 profile (n_cpu_moe=$N) + K96 swap8 Q4" "${M[@]}" --model "K128q4=$FT/k128-q4_k_m.gguf,n_cpu_moe=$N" --model "K96_swap8_q4=$R/r28-candidates/swap8-96-q4_k_m.gguf"||exit $?
fi
if [[ ! -e $V3/panels/source-zhmy120.json ]];then
  $EPY -I -B "$D/make-source-panel.py" "$V3/panels/source-zhmy120.json" 60 zh-my,my-zh||exit $?
fi
if [[ ! -e $R/r30-wide-source-v1/result.json ]];then
  M=(--model "K64_rlr1e4_s54_mp=$R/r30-distill-v3/delivery/r30-distill-v3-rlr1e4-s54/k64-q4mp.gguf")
  for spec in "$@";do [[ ${spec%%=*} == K64_rlr1e4_s54_mp ]]||M+=(--model "$spec");done
  evalrun "$V3/panels/source-zhmy120.json" r30-wide-source-v1 40 "three-teacher source panel prompts (zh-my/my-zh, 60 each): agreement with K128 fast profile, no reference" "${M[@]}" --model "K128q4=$FT/k128-q4_k_m.gguf,n_cpu_moe=$N" --model "K96_swap8_q4=$R/r28-candidates/swap8-96-q4_k_m.gguf"||exit $?
fi
date -u +%FT%TZ >"$V3/stage2c.done";echo "STAGE2C_COMPLETE $(date -u +%FT%TZ)"
