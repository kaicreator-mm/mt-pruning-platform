#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; C=$R/r33-code-v3; O=$R/r33-evidence-v1/c01-complement-v1/physical; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 093d310836ff09c06f895376710fa5fb92af1bdcefeca664dd6ee9bd9b94be26 "$O/receipt.json"
check f0f24fc0fa676eb5ac60349c7701d96deb57455d37c0b607348f1259491ce23f "$O/fixed-eval-plan.json"
check 6bbd62efff6e3af0056910cc0599cd9ff7116c7a36716e2ff01231b05d3b0d4b "$O/dev-eval-plan.json"
test "$(git hash-object "$C/r33_g01_complement.py")" = 9dc0a7bb917379b5f3503704f9d0f8047a25c056
test ! -e "$R/r33-c01-fixed40-v1";test ! -e "$R/r33-c01-dev32-v1";test ! -e "$O/paired-result.json"
for arm in fixed dev; do
 if test "$arm" = fixed; then name=r33-c01-fixed40-v1; else name=r33-c01-dev32-v1; fi
 p="$O/$arm-eval-plan.json";h=$(sha256sum "$p"|cut -d' ' -f1)
 "$E" -I -B - "$p" "$R/$name" <<'PY'
import json,sys
assert json.load(open(sys.argv[1]))['run_root']==sys.argv[2]
PY
 bash "$V/lease-step.sh" "$name" gpu 25 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$p" "$h"
done
bash "$V/lease-step.sh" r33-g01-paired-readback cpu 10 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$E" -B "$C/r33_g01_complement.py" analyze
sha256sum "$O/paired-result.json"
