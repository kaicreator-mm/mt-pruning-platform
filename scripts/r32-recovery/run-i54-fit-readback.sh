#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; W=$D/i54-functional-composition-v1; O=$W/fit-readback-v1; E=$HOME/miniconda3/envs/mt-pruning/bin/python
test "$(git hash-object "$D/i54-fit-readback.py")" = eafb46c8ced91fd6d14de7428063cc58ffc7774c
test ! -e "$O"; test ! -e "$R/r32-i54-fit-readback-v1"
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
bash "$V/lease-step.sh" r32-i54-fit-prepare cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -I -B "$D/i54-fit-readback.py" prepare
bash "$V/lease-step.sh" r32-i54-fit-plan cpu 10 -- "$E" -I -B "$V/make-eval-plan.py" "$O/eval-plan.json" r32-i54-fit-readback-v1 "$O/panel.json" --note "I54 fit-only diagnostic after terminal held failure, no quality or training admission" --model "precision=$W/precision/k64-q4mp.gguf" --model "ordinary=$W/ordinary/k64-q4mp.gguf"
"$E" -I -B - "$O/eval-plan.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]));assert p['rows']==8 and p['max_requests']==20
assert {r['name']:r['sha256'] for r in p['models']}=={'precision':'429f9d26c757a43f870886ae0b23c98aa7a4dc1a0388855c5dec4a95be20179a','ordinary':'d2bd816e16614439bc9102a31810999188b797c08d260868f7f9d160e5c0d9ca'}
PY
h=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1); echo PLAN=$h
bash "$V/lease-step.sh" r32-i54-fit-readback-v1 gpu 20 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r32-i54-fit-analyze cpu 10 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -I -B "$D/i54-fit-readback.py" analyze
sha256sum "$O/result.json"
