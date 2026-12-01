#!/usr/bin/env bash
# GPU stage 2b: the long distillation run (batched v3 trainer, periodic
# checkpoints), mixed-precision export of selected checkpoints, and evaluation
# of base (MP + pure Q4) vs exported checkpoints on ALT dev42, FLORES panel78
# and the 600-row FLORES-dev panel.
# Usage: stage2b-distill.sh <tag> <steps> <lr> <save_csv> <export_csv> [train_max_minutes] [variant=k64|k64r|k96]
set -uo pipefail
TAG=$1;STEPS=$2;LR=$3;SAVE=$4;EXPORT=$5;MAXMIN=${6:-170};VARIANT=${7:-k64}
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;MP=$D/mp;V3=$R/r30-distill-v3
EPY=/home/cc/miniconda3/envs/mt-pruning/bin/python;TPY=$R/r29-k64-qlora-feas-v1/venv/bin/python;LS=$D/lease-step.sh
P78=/opt/mt-pruning/r27-direct-dev156-v1/panel.json;RUN=r30-distill-v3-$TAG
exec >>"$V3/stage2b-$TAG.log" 2>&1
echo "STAGE2B_START $TAG $(date -u +%FT%TZ) steps=$STEPS lr=$LR save=$SAVE export=$EXPORT"
[[ -e $V3/runs/$RUN ]]&&{ echo "RUN_PRESENT $RUN";exit 3;}
if [[ ! -e $V3/runs/$RUN/receipt.json ]];then
  RESUME=()
  if compgen -G "$V3/runs/$RUN/step-*.pt" >/dev/null;then
    last=$(ls "$V3/runs/$RUN"/step-*.pt|sort|tail -1);RESUME=(--resume "$last");echo "RESUME_FROM $last"
  fi
  bash "$LS" "$RUN" gpu "$MAXMIN" -- "$TPY" -I -B "$D/train-v3.py" --run "$RUN" --variant "$VARIANT" --train "$V3/data/train.jsonl" --dev "alt=$V3/data/dev-alt.jsonl" --dev "teacher=$V3/data/dev-teacher.jsonl" --steps "$STEPS" --lr "$LR" --warmup 10 --batch 4 --accum 1 --save "$SAVE" "${RESUME[@]+"${RESUME[@]}"}"||exit $?
fi
MODELS=(--model "K64_base_mp=$MP/robust64-q4mp.gguf" --model "K64_base_q4=$R/r28-candidates/robust64-q4_k_m.gguf")
for ck in ${EXPORT//,/ };do
  arm="$RUN-s$ck";pt="$V3/runs/$RUN/step-$(printf %04d "$ck").pt"
  [[ -e $pt ]]||{ echo "MISSING_CHECKPOINT $pt";exit 4;}
  sha=$(sha256sum "$pt"|cut -d' ' -f1)
  bash "$D/export-mp.sh" "$arm" "$pt" "$sha" "$VARIANT"||exit $?
  MODELS+=(--model "K64_${TAG}_s${ck}_mp=$V3/delivery/$arm/k64-q4mp.gguf")
done
evalrun(){ local panel=$1 name=$2 maxmin=$3 note=$4 sha;shift 4
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/$name.json" "$name" "$panel" --note "$note" "${MODELS[@]}"||return $?
  sha=$(sha256sum "$V3/plans/$name.json"|cut -d' ' -f1)
  bash "$LS" "$name" gpu "$maxmin" --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$V3/plans/$name.json" "$sha"
}
evalrun "$V3/panels/alt-dev42.json" "r30-$TAG-dev42" 30 "distill $TAG exported in mixed precision vs MP/Q4 controls"||exit $?
evalrun "$P78" "r30-$TAG-p78" 40 "distill $TAG exported in mixed precision vs MP/Q4 controls"||exit $?
# The 600-row panel is reserved for the checkpoints selected on dev42+p78 (stage2c).
date -u +%FT%TZ >"$V3/stage2b-$TAG.done";echo "STAGE2B_COMPLETE $TAG $(date -u +%FT%TZ)"
