#!/usr/bin/env bash
# GPU stage 3: transfer the working distillation recipe to K96 (swap8-96 mask).
# K96 NF4 leaves no room for batching on 16 GB, so this is batch 1 for half an
# epoch (212 steps) with a mixed-precision control of the same mask, one export of
# the best checkpoint by ALT-reference dev NLL, small panels and the wide panel.
# Usage: stage3-k96.sh <n_cpu_moe for K128 Q4> <steps> <save_csv> [skip_wide=0|1]
set -uo pipefail
N=${1:-14};STEPS=${2:-212};SAVE=${3:-"53,106,159,212"};SKIP_WIDE=${4:-0}
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;FT=$R/r30-fast-teacher-v1;V3=$R/r30-distill-v3;RUNS=$V3/runs;DEL=$V3/delivery;RUN=r30-distill-v3-k96
EPY=/home/cc/miniconda3/envs/mt-pruning/bin/python;TPY=$R/r29-k64-qlora-feas-v1/venv/bin/python;LS=$D/lease-step.sh;Q=$R/r20-r1/build/bin/llama-quantize
export LD_LIBRARY_PATH=$R/r20-r1/conda/lib XDG_RUNTIME_DIR=/run/user/1000
exec >>"$V3/stage3-k96.log" 2>&1
echo "STAGE3_START $(date -u +%FT%TZ) steps=$STEPS save=$SAVE"
# 0. mixed-precision control for the swap8-96 mask
[[ -e $D/mp/swap8-96-q4mp.gguf ]]||bash "$LS" r30-build-k96mp-base cpu 25 -- "$Q" --tensor-type-file "$D/mp-rules.txt" "$R/r28-candidates/swap8-96-f16.gguf" "$D/mp/swap8-96-q4mp.gguf" Q4_K_M 16||exit $?
# 1. training (batch 1)
TRAIN="--train $V3/data/train.jsonl --dev alt=$V3/data/dev-alt.jsonl --dev teacher=$V3/data/dev-teacher.jsonl --lr 1e-4 --batch 1 --accum 1"
if [[ ! -e $RUNS/$RUN/receipt.json ]];then
  RESUME=()
  if compgen -G "$RUNS/$RUN/step-*.pt" >/dev/null;then last=$(ls "$RUNS/$RUN"/step-*.pt|sort|tail -1);RESUME=(--resume "$last");echo "RESUME_FROM $last";fi
  bash "$LS" "$RUN" gpu 150 -- "$TPY" -I -B "$D/train-v3.py" --run "$RUN" --variant k96 $TRAIN --steps "$STEPS" --warmup 10 --save "$SAVE" "${RESUME[@]+"${RESUME[@]}"}"||exit $?
fi
# 2. rank checkpoints by ALT-reference dev NLL (the final receipt covers the last step)
for f in $(ls "$RUNS/$RUN"/step-*.pt 2>/dev/null);do
  ck=$(basename "$f" .pt);ck=$((10#${ck#step-}))
  [[ $ck == $STEPS ]]&&continue
  [[ -e $RUNS/$RUN/receipt-eval-$(printf %04d $ck).json ]]||bash "$LS" "$RUN" gpu 20 -- "$TPY" -I -B "$D/train-v3.py" --run "$RUN" --variant k96 $TRAIN --steps $((STEPS+1)) --resume "$f" --eval-only||exit $?
done
BEST=$($EPY -I -B - <<'PY'
import json,pathlib,sys
runs=pathlib.Path("/home/cc/.cache/mt-pruning/r30-distill-v3/runs/r30-distill-v3-k96");res={}
for f in sorted(runs.glob("receipt-eval-*.json"))+sorted(runs.glob("receipt*.json")):
    d=json.load(open(f))
    if "after" in d and "steps" in d:res[d["steps"]]=sum(v["nll"] for v in d["after"]["alt"].values())/6
for s,a in sorted(res.items()):print("# step %d alt_mean_nll %.4f"%(s,a),file=sys.stderr)
print(min(res,key=res.get))
PY
)
echo "BEST_K96_CHECKPOINT $BEST"
# 3. export the best checkpoint against the K96 mixed-precision control
arm="$RUN-s$BEST";pt="$RUNS/$RUN/step-$(printf %04d $BEST).pt"
[[ -e $DEL/$arm/q4mp-receipt.json ]]||{ sha=$(sha256sum "$pt"|cut -d' ' -f1);bash "$D/export-mp.sh" "$arm" "$pt" "$sha" k96 "$D/mp/swap8-96-q4mp.gguf"||exit $?; }
# 4. small panels, then the wide panel under its own run name (same 600-row panel, so
#    per-sentence scores pair offline with the K64/K128 wide results)
M=(--model "K96_base_q4=$R/r28-candidates/swap8-96-q4_k_m.gguf" --model "K96_base_mp=$D/mp/swap8-96-q4mp.gguf" --model "K96_distill_s${BEST}_mp=$DEL/$arm/k64-q4mp.gguf")
for spec in "r30-k96-dev42|$V3/panels/alt-dev42.json|40" "r30-k96-p78|/opt/mt-pruning/r27-direct-dev156-v1/panel.json|50";do
  IFS='|' read -r name panel maxmin <<<"$spec"
  [[ -e $R/$name/result.json ]]&&continue
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/$name.json" "$name" "$panel" --note "K96 distillation vs K96 Q4 / MP controls" "${M[@]}"||exit $?
  sha=$(sha256sum "$V3/plans/$name.json"|cut -d' ' -f1);bash "$LS" "$name" gpu "$maxmin" --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$V3/plans/$name.json" "$sha"||exit $?
done
# wide panel for the distilled K96 only (K96 swap8 Q4 and the K128 Q4 proxy are already on the same panel)
if [[ $SKIP_WIDE != 1 && ! -e $R/r30-k96-fd600/result.json ]];then
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/r30-k96-fd600.json" r30-k96-fd600 "$V3/panels/flores-dev600.json" --note "distilled K96 on the 600-row public FLORES dev panel" --model "K96_distill_s${BEST}_mp=$DEL/$arm/k64-q4mp.gguf"||exit $?
  sha=$(sha256sum "$V3/plans/r30-k96-fd600.json"|cut -d' ' -f1);bash "$LS" r30-k96-fd600 gpu 40 --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$V3/plans/r30-k96-fd600.json" "$sha"||exit $?
fi
date -u +%FT%TZ >"$V3/stage3-k96.done";echo "STAGE3_COMPLETE $(date -u +%FT%TZ)"
