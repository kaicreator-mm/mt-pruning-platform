#!/usr/bin/env bash
# GPU stage 2d: deployment decoding parameters for one candidate on the 600-row
# panel. The research protocol is pinned greedy; these variants change only the
# request (same server, same model): low-temperature sampling and greedy with a
# repetition penalty. Determinism witness rows stay valid (seed 0 per request).
# Usage: stage2d-decode.sh <candidate.gguf> <tag>
set -uo pipefail
CAND=$1;TAG=$2
R=/home/cc/.cache/mt-pruning;D=$R/r30-k64-distill-v2;V3=$R/r30-distill-v3
EPY=/home/cc/miniconda3/envs/mt-pruning/bin/python;LS=$D/lease-step.sh
exec >>"$V3/stage2d-$TAG.log" 2>&1
echo "STAGE2D_START $TAG $(date -u +%FT%TZ) $CAND sha=$(sha256sum "$CAND"|cut -c1-16)"
$EPY -I -B "$D/make-eval-plan.py" "$V3/plans/decode-$TAG.json" "r30-decode-$TAG" "$V3/panels/flores-dev600.json" --note "deployment decoding variants of $TAG on 600 public FLORES dev rows (request-level overrides, pinned greedy server)" \
  --model "${TAG}_greedy=$CAND" \
  --model "${TAG}_t0.2=$CAND,req=temperature=0.2;top_k=20;top_p=0.9" \
  --model "${TAG}_rp1.1=$CAND,req=repeat_penalty=1.1;repeat_last_n=64"||exit $?
sha=$(sha256sum "$V3/plans/decode-$TAG.json"|cut -d' ' -f1)
bash "$LS" "r30-decode-$TAG" gpu 60 --hold-akg-lock -- "$EPY" -I -B "$D/evaluate-models.py" "$V3/plans/decode-$TAG.json" "$sha"||exit $?
date -u +%FT%TZ >"$V3/stage2d-$TAG.done";echo "STAGE2D_COMPLETE $TAG $(date -u +%FT%TZ)"
