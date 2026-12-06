#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; V=$R/r30-k64-distill-v2; W=$D/i54-functional-composition-v1; P=$R/r29-k64-qlora-feas-v1/venv/bin/python
test "$(git hash-object "$D/i54-matched-ce.py")" = 172f1a1af8981f7f27b79ecd9d553a504342f3b4
test "$(sha256sum "$W/train.json"|cut -d' ' -f1)" = 8138e8cce39314ffbfe7d3f0c79f515e22a7760270e00f5fdde6c9140a15eaea
test "$(sha256sum "$V/lease-step.sh"|cut -d' ' -f1)" = 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a
test ! -e "$W/precision"; test ! -e "$W/ordinary"
for arm in precision ordinary; do
 bash "$V/lease-step.sh" "r32-i54-train-$arm" gpu 25 --hold-akg-lock -- /usr/bin/env OMP_NUM_THREADS=4 "$P" -I -B "$D/i54-matched-ce.py" "$arm"
 test -s "$W/$arm/result.json"; sha256sum "$W/$arm/result.json"
done
"$P" -I -B - "$W" <<'PY'
import pathlib,json,sys
w=pathlib.Path(sys.argv[1]);a,b=[json.load(open(w/k/'result.json')) for k in ('precision','ordinary')]
assert a['target_hashes']==b['target_hashes'] and a['initial_hashes']==b['initial_hashes'] and a['checkpoint_sha256']!=b['checkpoint_sha256']
assert all(len(x['terms'])==8 and x['changed_adapter_tensors']>0 for x in (a,b))
assert all([r['id'] for r in u['rows'][2:]]==[r['id'] for r in v['rows'][2:]] for u,v in zip(a['terms'],b['terms']))
print('MATCHED_TERMINAL')
PY
