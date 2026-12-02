#!/usr/bin/env bash
# GPU stage 2d (K96 part): K96 swap8 Q4 with repetition penalty 1.1 over the last 64
# tokens on the 600-row public FLORES-dev panel. Pinned greedy server; the
# override is request-level only. (The temperature-0.2 variant was rejected by the
# pinned greedy validator by design and is not pursued.)
set -uo pipefail
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;V3=$R/r30-distill-v3
EPY=/home/cc/miniconda3/envs/mt-pruning/bin/python;LS=$D/lease-step.sh
exec >>"$V3/stage2d.log" 2>&1
echo "STAGE2D_K96_START $(date -u +%FT%TZ)"
[[ -e $R/r30-decode-k96/result.json ]]||{
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/decode-k96.json" r30-decode-k96 "$V3/panels/flores-dev600.json" --note "K96 swap8 Q4 with repetition penalty 1.1 (request override on the pinned greedy server)" \
    --model "K96_swap8_q4_rp1.1=$R/r28-candidates/swap8-96-q4_k_m.gguf,req=repeat_penalty=1.1|repeat_last_n=64"||exit $?
  sha=$(sha256sum "$V3/plans/decode-k96.json"|cut -d' ' -f1)
  bash "$LS" r30-decode-k96 gpu 40 --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$V3/plans/decode-k96.json" "$sha"||exit $?
}
date -u +%FT%TZ >"$V3/stage2d.done";echo "STAGE2D_COMPLETE $(date -u +%FT%TZ)"
