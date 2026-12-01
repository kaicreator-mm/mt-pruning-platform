#!/usr/bin/env bash
# GPU stage 3: transfer the working distillation recipe to K96 (swap8-96 mask).
# K96 NF4 leaves no room for batching on 16 GB: batch 1, one epoch (425 steps),
# checkpoints at half and full epoch; mixed-precision control of the same mask;
# small panels for both checkpoints, wide panel for both.
# Usage: stage3-k96.sh <steps=425> <save_csv="212,425"> <export_csv="212,425"> [skip_wide=0|1]
set -uo pipefail
STEPS=${1:-425};SAVE=${2:-"212,425"};EXPORT=${3:-"212,425"};SKIP_WIDE=${4:-0}
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;V3=$R/r30-distill-v3;RUNS=$V3/runs;DEL=$V3/delivery;RUN=r30-distill-v3-k96
EPY=/home/cc/miniconda3/envs/mt-pruning/bin/python;TPY=$R/r29-k64-qlora-feas-v1/venv/bin/python;LS=$D/lease-step.sh;Q=$R/r20-r1/build/bin/llama-quantize
export LD_LIBRARY_PATH=$R/r20-r1/conda/lib XDG_RUNTIME_DIR=/run/user/1000
exec >>"$V3/stage3-k96.log" 2>&1
echo "STAGE3_START $(date -u +%FT%TZ) steps=$STEPS save=$SAVE export=$EXPORT"
[[ -e $D/mp/swap8-96-q4mp.gguf ]]||bash "$LS" r30-build-k96mp-base cpu 25 -- "$Q" --tensor-type-file "$D/mp-rules.txt" "$R/r28-candidates/swap8-96-f16.gguf" "$D/mp/swap8-96-q4mp.gguf" Q4_K_M 16||exit $?
TRAIN="--train $V3/data/train.jsonl --dev alt=$V3/data/dev-alt.jsonl --dev teacher=$V3/data/dev-teacher.jsonl --lr 1e-4 --batch 1 --accum 1"
for attempt in 1 2 3;do   # K96 sits at the 16 GB edge (v2 pilot peak 15.7 GB): resume from the latest checkpoint after an OOM
  [[ -e $RUNS/$RUN/receipt.json ]]&&break
  RESUME=()
  if compgen -G "$RUNS/$RUN/step-*.pt" >/dev/null;then last=$(ls "$RUNS/$RUN"/step-*.pt|sort|tail -1);RESUME=(--resume "$last");echo "RESUME_FROM $last";fi
  bash "$LS" "$RUN" gpu 150 -- env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$TPY" -I -B "$D/train-v3.py" --run "$RUN" --variant k96 $TRAIN --steps "$STEPS" --warmup 10 --save "53,106,159,212,265,318,371,425" "${RESUME[@]+"${RESUME[@]}"}"||{ echo "TRAIN_ATTEMPT_${attempt}_FAILED rc=$?";continue;}
  break
done
[[ -e $RUNS/$RUN/receipt.json ]]||{ echo "K96_TRAINING_NOT_COMPLETE";exit 5;}
M=(--model "K96_base_q4=$R/r28-candidates/swap8-96-q4_k_m.gguf" --model "K96_base_mp=$D/mp/swap8-96-q4mp.gguf")
for ck in ${EXPORT//,/ };do
  arm="$RUN-s$ck";pt="$RUNS/$RUN/step-$(printf %04d $ck).pt";[[ -e $pt ]]||{ echo "MISSING_CHECKPOINT $pt";exit 4;}
  [[ -e $DEL/$arm/q4mp-receipt.json ]]||{ sha=$(sha256sum "$pt"|cut -d' ' -f1);bash "$D/export-mp.sh" "$arm" "$pt" "$sha" k96 "$D/mp/swap8-96-q4mp.gguf"||exit $?; }
  M+=(--model "K96_distill_s${ck}_mp=$DEL/$arm/k64-q4mp.gguf")
done
for spec in "r30-k96-dev42|$V3/panels/alt-dev42.json|40" "r30-k96-p78|/opt/mt-pruning/r27-direct-dev156-v1/panel.json|50";do
  IFS='|' read -r name panel maxmin <<<"$spec";[[ -e $R/$name/result.json ]]&&continue
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/$name.json" "$name" "$panel" --note "K96 distillation vs K96 Q4 / MP controls" "${M[@]}"||exit $?
  sha=$(sha256sum "$V3/plans/$name.json"|cut -d' ' -f1);bash "$LS" "$name" gpu "$maxmin" --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$V3/plans/$name.json" "$sha"||exit $?
done
# wide panel for the distilled K96 checkpoints only (K96 swap8 Q4 and the K128 Q4 proxy are already on it)
if [[ $SKIP_WIDE != 1 && ! -e $R/r30-k96-fd600/result.json ]];then
  MW=();for ck in ${EXPORT//,/ };do MW+=(--model "K96_distill_s${ck}_mp=$DEL/$RUN-s$ck/k64-q4mp.gguf");done
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/r30-k96-fd600.json" r30-k96-fd600 "$V3/panels/flores-dev600.json" --note "distilled K96 checkpoints on the 600-row public FLORES dev panel" "${MW[@]}"||exit $?
  sha=$(sha256sum "$V3/plans/r30-k96-fd600.json"|cut -d' ' -f1);bash "$LS" r30-k96-fd600 gpu 60 --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$V3/plans/r30-k96-fd600.json" "$sha"||exit $?
fi
date -u +%FT%TZ >"$V3/stage3-k96.done";echo "STAGE3_COMPLETE $(date -u +%FT%TZ)"
