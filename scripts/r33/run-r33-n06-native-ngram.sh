#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; C=$R/r33-code-v3; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; O=$R/r33-evidence-v1/n06-native-ngram-v1
M=$D/anchor-fusion-v1/k64-q4mp.gguf; PANEL=$R/r33-evidence-v1/c01-complement-v1/physical/dev-panel.json
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 8e88bb781a86d8d23b2d6f2271cf6999b39071b34cca408af02005aabad7f017 "$PANEL"
test ! -e "$R/r33-n06-native-ngram-v1"; mkdir -m 700 "$O"
bash "$V/lease-step.sh" r33-n06-plan cpu 10 -- "$E" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r33-n06-native-ngram-v1 "$PANEL" --note "R33 N06 one fixed native ngram-simple N3 M8 minhits1, exact frozen Fusion, speed/equivalence only" --model "plain=$M,extra=--spec-type;none" --model "ngram=$M,extra=--spec-type;ngram-simple;--spec-ngram-simple-size-n;3;--spec-ngram-simple-size-m;8;--spec-ngram-simple-min-hits;1"
"$E" -I -B - "$O/eval-plan.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]));assert p['rows']==32 and p['max_requests']==68
assert all(m['sha256']=='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170' for m in p['models'])
assert p['models'][0]['extra_args']==['--spec-type','none'] and p['models'][1]['extra_args']==['--spec-type','ngram-simple','--spec-ngram-simple-size-n','3','--spec-ngram-simple-size-m','8','--spec-ngram-simple-min-hits','1']
PY
h=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1);echo PLAN "$h"
bash "$V/lease-step.sh" r33-n06-native-ngram-v1 gpu 20 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r33-n06-readback cpu 10 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$E" -B "$C/r33_n06_native_ngram.py"
sha256sum "$O/result.json"
