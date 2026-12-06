#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; C=$R/r33-code-v3; O=$R/r33-evidence-v1/c01-complement-v1/physical; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; W=$D/i58-primary-cohort-v1
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 93404afad0ea9cf1949691fa1b32b9e1b8077d5a2309c24875d929bb165e1c2b "$W/panel.json"
deadline=$((SECONDS+1000))
while :; do
 state=$(systemctl --user show r33-f01-complement-export.service -p ActiveState --value)
 case "$state" in
 active|activating|deactivating) test "$SECONDS" -lt "$deadline"; sleep 10;;
 inactive) test "$(systemctl --user show r33-f01-complement-export.service -p Result --value)" = success; break;;
 *) echo "F01 not successful: $state" >&2; exit 1;;
 esac
done
test -s "$O/receipt.json";test -s "$O/k64-q4mp.gguf"
bash "$V/lease-step.sh" r33-g01-prepare cpu 10 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" "$E" -B "$C/r33_g01_complement.py" prepare
bash "$V/lease-step.sh" r33-g01-fixed-plan cpu 10 -- "$E" -I -B "$V/make-eval-plan.py" "$O/fixed-eval-plan.json" r33-c01-fixed40-v1 "$W/panel.json" --note "R33 fixed40 existing exposed baseline, candidate only" --model "candidate=$O/k64-q4mp.gguf"
bash "$V/lease-step.sh" r33-g01-dev-plan cpu 10 -- "$E" -I -B "$V/make-eval-plan.py" "$O/dev-eval-plan.json" r33-c01-dev32-v1 "$O/dev-panel.json" --note "R33 fixed metadata selected dev32, three actual arms, no native200" --model "fusion=$D/anchor-fusion-v1/k64-q4mp.gguf" --model "primary_fusion=$D/i56-primary-transfer-v1/primary_fusion.gguf" --model "candidate=$O/k64-q4mp.gguf"
"$E" -I -B - "$O" <<'PY'
import json,pathlib,sys
o=pathlib.Path(sys.argv[1]);r=json.loads((o/'receipt.json').read_text());f=json.loads((o/'fixed-eval-plan.json').read_text());d=json.loads((o/'dev-eval-plan.json').read_text())
assert f['rows']==40 and f['max_requests']==42 and d['rows']==32 and d['max_requests']==102
assert {a['name']:a['sha256'] for a in f['models']}=={'candidate':r['model_sha256']}
assert {a['name']:a['sha256'] for a in d['models']}=={'candidate':r['model_sha256'],'fusion':'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170','primary_fusion':'14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'}
PY
for arm in fixed dev; do
 p="$O/$arm-eval-plan.json";h=$(sha256sum "$p"|cut -d' ' -f1);echo PLAN "$arm" "$h"
 bash "$V/lease-step.sh" "r33-g01-$arm-eval" gpu 25 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$p" "$h"
done
bash "$V/lease-step.sh" r33-g01-paired-readback cpu 10 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$E" -B "$C/r33_g01_complement.py" analyze
sha256sum "$O/paired-result.json"
