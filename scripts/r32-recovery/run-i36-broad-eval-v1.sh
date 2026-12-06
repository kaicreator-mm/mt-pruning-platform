#!/bin/bash
# Run only after paired scope review; no training, no automatic release.
set -euo pipefail
R=$HOME/.cache/mt-pruning
D=$R/r32-capability-recovery-v2
V=$R/r30-k64-distill-v2
W=$D/i36-prospective-recovery-v1
E=$HOME/miniconda3/envs/mt-pruning/bin/python
A=$D/i36_broad_eval.py
verdict=${1:?explicit source-grounded verdict JSON required}
expected=${2:?expected verdict SHA256 required}
check(){ printf '%s  %s\n' "$1" "$2" | sha256sum -c; }
check "$expected" "$verdict"
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 565ed5a4377e1c9d5595e04485fd9810d050e9ac8668bde3ad9808c798ee20af "$V/make-eval-plan.py"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
test ! -e "$W/broad-admission.json"
bash "$V/lease-step.sh" r32-i36-broad-admit cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -I -B "$A" prepare "$verdict"
selected=$("$E" -I -B -c 'import json,sys;print(" ".join(json.load(open(sys.argv[1]))["arms"]))' "$W/broad-admission.json")
if [[ -z "$selected" ]]; then echo "NO_QUALIFIED_ARM_NO_GPU"; exit 0; fi
read -r -a arms <<< "$selected"
args=()
for arm in "${arms[@]}"; do
 case "$arm" in ce|contrast) args+=(--model "$arm=$W/$arm/k64-q4mp.gguf");; *) exit 1;; esac
done
for name in native dev; do
 case "$name" in native) panel=$R/r31-k64-small-v1/flores-zhmy200.json;; dev) panel=$D/i01-source-target-v1/development.json;; esac
 unit=r32-i36-$name-eval-v1; plan=$W/$name-eval-plan.json
 test ! -e "$plan"; test ! -e "$R/$unit"
 bash "$V/lease-step.sh" "$unit-plan" cpu 15 -- "$E" -I -B "$V/make-eval-plan.py" "$plan" "$unit" "$panel" --note "I36 held-screen-positive actual development comparison, no release qualification" "${args[@]}"
 "$E" -I -B - "$W/broad-admission.json" "$plan" <<'PY'
import json,sys
a,p=[json.load(open(f)) for f in sys.argv[1:]]
assert {m["name"]:m["sha256"] for m in p["models"]}=={n:m["model_sha256"] for n,m in a["models"].items()}
PY
 h=$(sha256sum "$plan"|cut -d' ' -f1)
 bash "$V/lease-step.sh" "$unit" gpu 35 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$plan" "$h"
 test -s "$R/$unit/complete.json"
done
bash "$V/lease-step.sh" r32-i36-broad-analyze cpu 15 -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 "$E" -I -B "$A" analyze "$verdict"
sha256sum "$W/broad-result.json"
