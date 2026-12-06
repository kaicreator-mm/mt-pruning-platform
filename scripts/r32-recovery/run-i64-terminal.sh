#!/bin/bash
set -euo pipefail
export XDG_RUNTIME_DIR=/run/user/$(id -u)
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; W=$D/i58-primary-cohort-v1; O=$D/i64-stored-direct-v1; E=$HOME/miniconda3/envs/mt-pruning/bin/python; P=$R/r29-k64-qlora-feas-v1/venv/bin/python
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
test "$(git hash-object "$D/i64_export.py")" = 111b17b25b22aeddf5f89d68a1d0cef97b967edd
test "$(git hash-object "$D/i64_eval.py")" = 96552adeb07dc1ca13da81929612b76a514991a8
test "$(git hash-object "$D/i64_semantic_gate.py")" = 6d77a38b0fdac94878ead4a6d9bce7a454ba4aa7
check 8180e99301b1088628b3598538ea28a68e44658f9a35c736e5d68b14265555ce "$O/runtime-preflight.json"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 93404afad0ea9cf1949691fa1b32b9e1b8077d5a2309c24875d929bb165e1c2b "$W/panel.json"
deadline=$((SECONDS+2700))
while :; do
 state=$(systemctl --user show r32-i64-stored-direct-v1.service -p ActiveState --value)
 case "$state" in
 active|activating|deactivating) test "$SECONDS" -lt "$deadline"; sleep 10;;
 inactive) test "$(systemctl --user show r32-i64-stored-direct-v1.service -p Result --value)" = success; break;;
 *) echo "I64 training not successful: $state" >&2; exit 1;;
 esac
done
test -s "$O/result.json"; test -s "$O/step-000018.pt"
test ! -e "$O/k64-q4mp.gguf"; test ! -e "$O/eval-plan.json"; test ! -e "$R/r32-i64-stored-eval-v1"
check 8180e99301b1088628b3598538ea28a68e44658f9a35c736e5d68b14265555ce "$O/runtime-preflight.json"
bash "$V/lease-step.sh" r32-i64-export cpu 20 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$P" -I -B "$D/i64_export.py"
bash "$V/lease-step.sh" r32-i64-eval-plan cpu 10 -- "$E" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-i64-stored-eval-v1 "$W/panel.json" --note "I64 stored-weight terminal18 exact I59 matched fixed I58 40 sources; original anchors reused" --model "stored_direct=$O/k64-q4mp.gguf"
"$E" -I -B - "$O" <<'PY'
import json,pathlib,sys
o=pathlib.Path(sys.argv[1]);p=json.load(open(o/'eval-plan.json'));e=json.load(open(o/'export-result.json'))
assert e['status']=='ACTUAL_I64_STORED_MATCHED_EXPORT' and e['targets']==336 and e['untouched']==430
assert p['rows']==40 and p['max_requests']==42 and {m['name']:m['sha256'] for m in p['models']}=={'stored_direct':e['output_sha256']}
PY
h=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1); echo PLAN=$h
bash "$V/lease-step.sh" r32-i64-stored-eval-v1 gpu 20 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r32-i64-paired-readback cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -I -B "$D/i64_eval.py"
sha256sum "$O/paired-result.json"
