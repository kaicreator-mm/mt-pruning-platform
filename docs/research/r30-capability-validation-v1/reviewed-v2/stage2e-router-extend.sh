#!/usr/bin/env bash
# GPU stage 2e: (1) same-step NLL attribution for the plain LoRA checkpoint 107,
# (2) extend the router-LoRA run from step 107 to 428 steps (3 more epochs) with
# half-epoch checkpoints, (3) dev-NLL for every router checkpoint, (4) export the
# two checkpoints with the lowest ALT-reference dev NLL, (5) small-panel evaluation,
# (6) wide-panel confirmation against K64 base Q4, K96 swap8 Q4 and the K128 Q4 proxy.
# Usage: stage2e-router-extend.sh <n_cpu_moe for K128 Q4> [skip_wide=0|1]
set -uo pipefail
N=${1:-14};SKIP_WIDE=${2:-0}
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;V3=$R/r30-distill-v3;RUNS=$V3/runs;DEL=$V3/delivery
EPY=/home/cc/miniconda3/envs/mt-pruning/bin/python;TPY=$R/r29-k64-qlora-feas-v1/venv/bin/python;LS=$D/lease-step.sh
exec >>"$V3/stage2e.log" 2>&1
echo "STAGE2E_START $(date -u +%FT%TZ) n_cpu_moe=$N"
TRAIN="--train $V3/data/train.jsonl --dev alt=$V3/data/dev-alt.jsonl --dev teacher=$V3/data/dev-teacher.jsonl --lr 1e-4 --batch 4 --accum 1"
# 1. attribution: plain LoRA at step 107 (same optimizer steps as the router run's first epoch)
[[ -e $RUNS/r30-distill-v3-lr1e4/receipt-eval-0107.json ]]||bash "$LS" r30-distill-v3-lr1e4 gpu 20 -- "$TPY" -I -B "$D/train-v3.py" --run r30-distill-v3-lr1e4 --variant k64 $TRAIN --steps 429 --resume "$RUNS/r30-distill-v3-lr1e4/step-0107.pt" --eval-only||exit $?
# 2. router run: continue to 428 steps (epochs 2-4)
[[ -e $RUNS/r30-distill-v3-rlr1e4/step-0428.pt ]]||bash "$LS" r30-distill-v3-rlr1e4 gpu 80 -- "$TPY" -I -B "$D/train-v3.py" --run r30-distill-v3-rlr1e4 --variant k64r $TRAIN --steps 428 --save 161,214,268,321,375,428 --resume "$RUNS/r30-distill-v3-rlr1e4/step-0107.pt"||exit $?
# 3. dev NLL of each router checkpoint (107 and 428 come from the training receipts)
for ck in 54 161 214 268 321 375;do
  [[ -e $RUNS/r30-distill-v3-rlr1e4/receipt-eval-$(printf %04d $ck).json ]]||bash "$LS" r30-distill-v3-rlr1e4 gpu 20 -- "$TPY" -I -B "$D/train-v3.py" --run r30-distill-v3-rlr1e4 --variant k64r $TRAIN --steps 429 --resume "$RUNS/r30-distill-v3-rlr1e4/step-$(printf %04d $ck).pt" --eval-only||exit $?
done
# 4. rank checkpoints by mean ALT-reference dev NLL; export the two best
BEST=$($EPY -I -B - <<'PY'
import json,pathlib,sys
runs=pathlib.Path("/home/cc/.cache/mt-pruning/r30-distill-v3/runs/r30-distill-v3-rlr1e4");res={}
for f in sorted(runs.glob("receipt-eval-*.json")):
    d=json.load(open(f));res[d["steps"]]=(sum(v["nll"] for v in d["after"]["alt"].values())/6,sum(v["nll"] for v in d["after"]["teacher"].values())/6)
for f in [runs/"receipt.json",runs/"receipt-resumed-0428.json"]:
    if f.exists():
        d=json.load(open(f));res[d["steps"]]=(sum(v["nll"] for v in d["after"]["alt"].values())/6,sum(v["nll"] for v in d["after"]["teacher"].values())/6)
for s,(a,t) in sorted(res.items()):print("# step %d alt_mean_nll %.4f teacher_mean_nll %.4f"%(s,a,t),file=sys.stderr)
print(",".join(str(s) for s,_ in sorted(res.items(),key=lambda x:x[1])[:2]))
PY
)
echo "BEST_ROUTER_CHECKPOINTS $BEST"
for ck in 54 107 ${BEST//,/ };do
  arm="r30-distill-v3-rlr1e4-s$ck";pt="$RUNS/r30-distill-v3-rlr1e4/step-$(printf %04d $ck).pt"
  [[ -e $DEL/$arm/q4mp-receipt.json ]]&&continue
  sha=$(sha256sum "$pt"|cut -d' ' -f1);bash "$D/export-mp.sh" "$arm" "$pt" "$sha" k64r||exit $?
done
# 5. small panels (dev42 + panel78): unique router checkpoints + controls
declare -A SEEN;STEPS=()
for ck in 54 107 ${BEST//,/ };do [[ -n ${SEEN[$ck]:-} ]]||{ SEEN[$ck]=1;STEPS+=($ck);};done
M=(--model "K64_base_q4=$R/r28-candidates/robust64-q4_k_m.gguf")
for ck in "${STEPS[@]}";do M+=(--model "K64_rlr1e4_s${ck}_mp=$DEL/r30-distill-v3-rlr1e4-s$ck/k64-q4mp.gguf");done
for spec in "r30-rlr1e4-dev42|$V3/panels/alt-dev42.json|40" "r30-rlr1e4-p78|/opt/mt-pruning/r27-direct-dev156-v1/panel.json|50";do
  IFS='|' read -r name panel maxmin <<<"$spec"
  [[ -e $R/$name/result.json ]]&&continue
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/$name.json" "$name" "$panel" --note "router-LoRA distillation checkpoints vs K64 Q4 control" "${M[@]}"||exit $?
  sha=$(sha256sum "$V3/plans/$name.json"|cut -d' ' -f1)
  bash "$LS" "$name" gpu "$maxmin" --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$V3/plans/$name.json" "$sha"||exit $?
done
[[ $SKIP_WIDE == 1 ]]&&{ echo "STAGE2E_SKIP_WIDE $(date -u +%FT%TZ)";exit 0;}
# 6. wide panel: final candidate set (+ K96 swap8 and the K128 Q4 proxy added by stage2c-wide.sh)
IFS=, read -r B1 B2 <<<"$BEST"
declare -A U;W=("K64_base_q4=$R/r28-candidates/robust64-q4_k_m.gguf" "K64_lr1e4_s214_mp=$DEL/r30-distill-v3-lr1e4-s214/k64-q4mp.gguf")
for ck in 107 $B1 $B2;do [[ -n ${U[$ck]:-} ]]||{ U[$ck]=1;W+=("K64_rlr1e4_s${ck}_mp=$DEL/r30-distill-v3-rlr1e4-s${ck}/k64-q4mp.gguf");};done
bash "$D/stage2c-wide.sh" "$N" "${W[@]}"||exit $?
date -u +%FT%TZ >"$V3/stage2e.done";echo "STAGE2E_COMPLETE $(date -u +%FT%TZ)"
