#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; C=$R/r33-code-v3; O=$R/r33-evidence-v1/b02-outcome-myzh-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 2c88ad3761e55cd9e7c6708f38e3b1762ee54d7597a0b39cc89f80a0f235fc4b "$D/capture-wave"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
"$P" -B - "$D" <<'PY'
import pathlib as P,json,hashlib,sys
D=P.Path(sys.argv[1]);old=json.loads((D/'plan.json').read_text())
for n,h in old['runtime_hashes'].items():assert hashlib.sha256((D.parent/'r28-flex/build/bin'/n).read_bytes()).hexdigest()==h
PY
bash "$V/lease-step.sh" r33-b02-outcome-prepare cpu 10 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" "$P" -B "$C/r33_b02_outcome_capture.py" prepare
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
for arm in fusion primary; do
 if test "$arm" = fusion; then M="$D/anchor-fusion-v1/k64-q4mp.gguf"; H=a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170
 else M="$D/i56-primary-transfer-v1/primary_fusion.gguf"; H=14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e; fi
 bash "$V/lease-step.sh" "r33-b02-outcome-$arm" gpu 25 --hold-akg-lock -- /bin/bash -c 'set -eu; printf "%s  %s\n" "$1" "$2"|sha256sum -c; exec "$3" "$2" 64 "$4" "$5" on' -- "$H" "$M" "$D/capture-wave" "$O/inputs.txt" "$O/$arm"
done
bash "$V/lease-step.sh" r33-b02-outcome-verify cpu 15 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" "$P" -B "$C/r33_b02_outcome_capture.py" verify
test -s "$O/capture-complete.json";sha256sum "$O/plan.json" "$O/capture-complete.json"
