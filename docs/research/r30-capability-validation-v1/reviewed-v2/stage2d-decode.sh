#!/usr/bin/env bash
# GPU stage 2d: deployment decoding parameters on the 600-row public FLORES-dev
# panel. The research protocol is pinned greedy; these variants change only the
# request (same server, same model): greedy with a repetition penalty and
# low-temperature sampling. Each result pairs offline with the greedy run.
# Usage: stage2d-decode.sh <cand_q4mp> <tag> <k96_q4>
set -uo pipefail
CAND=$1;TAG=$2;K96=$3
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;V3=$R/r30-distill-v3
EPY=/home/cc/miniconda3/envs/mt-pruning/bin/python;LS=$D/lease-step.sh
exec >>"$V3/stage2d.log" 2>&1
echo "STAGE2D_START $TAG $(date -u +%FT%TZ)"
[[ -e $R/r30-decode-v1/result.json ]]||{
  $EPY -I -B "$D/make-eval-plan.py" "$V3/plans/decode-v1.json" r30-decode-v1 "$V3/panels/flores-dev600.json" --note "deployment decoding variants (request-level overrides on the pinned greedy server): repetition penalty 1.1 (last 64 tokens) and temperature 0.2/top-k 20/top-p 0.9" \
    --model "${TAG}_rp1.1=$CAND,req=repeat_penalty=1.1;repeat_last_n=64" \
    --model "${TAG}_t0.2=$CAND,req=temperature=0.2;top_k=20;top_p=0.9" \
    --model "K96_swap8_q4_rp1.1=$K96,req=repeat_penalty=1.1;repeat_last_n=64"||exit $?
  sha=$(sha256sum "$V3/plans/decode-v1.json"|cut -d' ' -f1)
  bash "$LS" r30-decode-v1 gpu 90 --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$V3/plans/decode-v1.json" "$sha"||exit $?
}
date -u +%FT%TZ >"$V3/stage2d.done";echo "STAGE2D_COMPLETE $(date -u +%FT%TZ)"
