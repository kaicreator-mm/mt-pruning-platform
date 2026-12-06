#!/bin/bash
set -euo pipefail
export XDG_RUNTIME_DIR=/run/user/$(id -u)
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; W=$D/i58-primary-cohort-v1; O=$D/i59-primary-direct-v1; E=$HOME/miniconda3/envs/mt-pruning/bin/python; P=$R/r29-k64-qlora-feas-v1/venv/bin/python
test "$(git hash-object "$D/i59_export_v2.py")" = f71c2688a25819b39bab9b0aead7ba102477b386
test "$(git hash-object "$D/test_i59_export_v2.py")" = eb1bb10ab7ee28df22f62f17e35153e996527356
test "$(git hash-object "$D/i59_eval.py")" = 0968993e317c03c3f407ef699bbfff7a668020fa
test "$(git hash-object "$D/test_i59_terminal.py")" = 1124bf595a0741f5161ace183013f3cbf84454e4
cd "$D"; "$E" -B -m unittest -v test_i59_terminal test_i59_export_v2
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 93404afad0ea9cf1949691fa1b32b9e1b8077d5a2309c24875d929bb165e1c2b "$W/panel.json"
deadline=$((SECONDS+1200))
while :; do
 state=$(systemctl --user show r32-i59-primary-direct-v1.service -p ActiveState --value)
 case "$state" in
 active|activating|deactivating) test "$SECONDS" -lt "$deadline"; sleep 5;;
 inactive) test "$(systemctl --user show r32-i59-primary-direct-v1.service -p Result --value)" = success; break;;
 *) echo "I59 training not successful: $state" >&2; exit 1;;
 esac
done
test -s "$O/result.json"; test -s "$O/step-000018.pt"; test -f "$O/k64-q4mp.gguf"; test ! -s "$O/k64-q4mp.gguf"; test ! -e "$O/failed-export-v1.empty"; mv -n "$O/k64-q4mp.gguf" "$O/failed-export-v1.empty"; test ! -e "$O/k64-q4mp.gguf"; test ! -e "$O/eval-plan.json"; test ! -e "$R/r32-i59-primary-eval-v1"
bash "$V/lease-step.sh" r32-i59-export-v2 cpu 20 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$P" -I -B "$D/i59_export_v2.py"
bash "$V/lease-step.sh" r32-i59-eval-plan cpu 10 -- "$E" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-i59-primary-eval-v1 "$W/panel.json" --note "I59 direct Primary terminal18 fixed I58 40 sources; actual zero-update anchor reused" --model "primary_direct=$O/k64-q4mp.gguf"
"$E" -I -B - "$O" <<'PY'
import json,pathlib,sys
o=pathlib.Path(sys.argv[1]);p=json.load(open(o/'eval-plan.json'));e=json.load(open(o/'export-result.json'))
assert e['status']=='ACTUAL_I59_PRIMARY_DIRECT_EXPORT' and e['targets']==336 and e['untouched']==430
assert p['rows']==40 and p['max_requests']==42 and {m['name']:m['sha256'] for m in p['models']}=={'primary_direct':e['output_sha256']}
PY
h=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1); echo PLAN=$h
bash "$V/lease-step.sh" r32-i59-primary-eval-v1 gpu 20 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r32-i59-paired-readback cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -I -B "$D/i59_eval.py"
sha256sum "$O/paired-result.json"
