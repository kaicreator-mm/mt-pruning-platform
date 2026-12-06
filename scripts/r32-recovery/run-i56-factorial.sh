#!/bin/bash
set -euo pipefail
export XDG_RUNTIME_DIR=/run/user/$(id -u)
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; O=$D/i56-primary-transfer-v1; E=$HOME/miniconda3/envs/mt-pruning/bin/python
test "$(git hash-object "$D/i56-factorial-analysis.py")" = 97bed2b2f665d842e3b7db85b9103feecc1d7cc0
# Wait only for the already submitted build, no new build or GPU lock while checking.
deadline=$((SECONDS+1200))
while :; do
 state=$(systemctl --user show r32-i56-primary-transfer-v2.service -p ActiveState --value)
 case "$state" in
 active|activating|deactivating) test "$SECONDS" -lt "$deadline"; sleep 5;;
 inactive) test "$(systemctl --user show r32-i56-primary-transfer-v2.service -p Result --value)" = success; break;;
 *) echo "I56 build not successful: $state" >&2; exit 1;;
 esac
done
test -s "$O/preflight.json"; test -s "$O/primary_mp-receipt.json"; test -s "$O/primary_fusion-receipt.json"; test -s "$O/panel.json"
test ! -e "$O/eval-plan.json"; test ! -e "$R/r32-i56-primary-transfer-v1"
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
bash "$V/lease-step.sh" r32-i56-factorial-plan cpu 15 -- "$E" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-i56-primary-transfer-v1 "$O/panel.json" --note "I56 fixed full primary mask factorial on all I52 historical non-native32; no new mask search" --model "robust_mp=$R/r30-k64-distill-v2/mp/robust64-q4mp.gguf" --model "primary_mp=$O/primary_mp.gguf" --model "primary_fusion=$O/primary_fusion.gguf"
"$E" -I -B - "$O" <<'PY'
import pathlib,json,sys
o=pathlib.Path(sys.argv[1]);p=json.load(open(o/'eval-plan.json'))
assert p['rows']==32 and p['max_requests']==102
m={'robust_mp':'de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d'}
for a in ('primary_mp','primary_fusion'):
 r=json.load(open(o/(a+'-receipt.json')));assert r['status']=='ACTUAL_EXACT_PRIMARY_MASK_TRANSFER' and r['routed_tensors']==235 and r['unchanged_tensors']==531;m[a]=r['model_sha256']
assert {x['name']:x['sha256'] for x in p['models']}==m
PY
h=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1); echo PLAN=$h
bash "$V/lease-step.sh" r32-i56-primary-transfer-v1 gpu 25 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r32-i56-factorial-readback cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -I -B "$D/i56-factorial-analysis.py"
sha256sum "$O/paired-result.json"
