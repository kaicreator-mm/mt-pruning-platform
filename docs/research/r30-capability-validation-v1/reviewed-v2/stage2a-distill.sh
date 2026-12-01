#!/usr/bin/env bash
# GPU stage 2a: wide FLORES-dev panel, K128 teacher generation on the 480 ALT
# train candidates with the validated fast-teacher profile, automatic data
# admission, and a 6-step batched-training smoke to measure s/step and VRAM
# before committing to the long distillation run.
# Usage: stage2a.sh <n_cpu_moe for the K128 Q4 fast teacher>
set -uo pipefail
N=${1:?n_cpu_moe}
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;FT=$R/r30-fast-teacher-v1;V3=$R/r30-distill-v3
EPY=/home/cc/miniconda3/envs/mt-pruning/bin/python;TPY=$R/r29-k64-qlora-feas-v1/venv/bin/python;LS=$D/lease-step.sh
P78=/opt/mt-pruning/r27-direct-dev156-v1/panel.json
exec >>"$V3/stage2a.log" 2>&1
echo "STAGE2A_START $(date -u +%FT%TZ) n_cpu_moe=$N"
[[ -e $V3/stage2a.done ]]&&{ echo ALREADY_DONE;exit 3; }
mkdir -p "$V3/panels" "$V3/plans" "$V3/runs" "$V3/delivery"
[[ -e $V3/panels/flores-dev600.json ]]||$EPY -I -B "$D/freeze-dev-wide.py" "$V3/panels/flores-dev600.json" 100||exit $?
[[ -e $V3/panels/alt-train480.json ]]||$EPY -I -B "$D/make-alt-panel.py" "$V3/panels/alt-train480.json" train||exit $?
[[ -e $V3/data/receipt.json ]]||{
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/teacher-alt480.json" r30-teacher-alt480-v1 "$V3/panels/alt-train480.json" --note "K128 Q4_K_M fast teacher (n_cpu_moe=$N) on ALT train candidates; training targets after automatic admission" --model "K128q4=$FT/k128-q4_k_m.gguf,n_cpu_moe=$N"||exit $?
  sha=$(sha256sum "$V3/plans/teacher-alt480.json"|cut -d' ' -f1)
  bash "$LS" r30-teacher-alt480-v1 gpu 120 --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$V3/plans/teacher-alt480.json" "$sha"||exit $?
  $EPY -I -B "$D/prepare-v3.py" "$V3/data" "$V3/r30-teacher-alt480-v1/K128q4/runs.jsonl" "$V3/panels/alt-train480.json" "K128 Q4_K_M n_cpu_moe=$N (fast teacher; agreement with pinned K128 F16 in r30-fastteacher-p78-v1)"||exit $?
}
[[ -e $V3/runs/r30-distill-v3-smoke ]]&&{ echo SMOKE_PRESENT;exit 3;}
bash "$LS" r30-distill-v3-smoke gpu 30 -- "$TPY" -I -B "$D/train-v3.py" --run r30-distill-v3-smoke --train "$V3/data/train.jsonl" --dev "alt=$V3/data/dev-alt.jsonl" --dev "teacher=$V3/data/dev-teacher.jsonl" --steps 6 --lr 1e-4 --warmup 2 --batch 4 --accum 1 --save 6||exit $?
date -u +%FT%TZ >"$V3/stage2a.done";echo "STAGE2A_COMPLETE $(date -u +%FT%TZ)"
