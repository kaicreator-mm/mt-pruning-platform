#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; C=$R/r33-code-v3; V=$R/r30-k64-distill-v2; E=$HOME/miniconda3/envs/mt-pruning/bin/python; O=$R/r33-evidence-v1/n06-native-ngram-v1
SOURCE=$R/r33-evidence-v1/c01-complement-v1/physical/dev-eval-plan.json
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check e4f88f6fbf4f50cb7077b31c841dd58e38fdb468ce5e6304d2425e0632e24522 "$V/evaluate-models.py"
check 6bbd62efff6e3af0056910cc0599cd9ff7116c7a36716e2ff01231b05d3b0d4b "$SOURCE"
test "$(git hash-object "$C/r33_n06_native_ngram.py")" = 8f0a51574f77d3ad905e3e64fc2b95957fe20e33
test -d "$O";test ! -e "$O/eval-plan.json";test ! -e "$R/r33-n06-native-ngram-v1"
"$E" -I -B - "$SOURCE" "$O/eval-plan.json" "$R/r33-n06-native-ngram-v1" <<'PY'
import pathlib as P,sys,json,hashlib
src,out,root=map(P.Path,sys.argv[1:]);p=json.loads(src.read_text())
assert hashlib.sha256(P.Path(p['panel']).read_bytes()).hexdigest()==p['panel_sha256']=='8e88bb781a86d8d23b2d6f2271cf6999b39071b34cca408af02005aabad7f017'
assert p['rows']==32 and p['max_requests']==102 and p['scope']=='R30_GENERIC_PANEL_RESEARCH'
m=next(m for m in p['models'] if m['name']=='fusion');assert m['sha256']=='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170' and m['bytes']==11294002976 and m['extra_args']==[]
p.update(run_root=str(root),models=[dict(m,name='plain',extra_args=['--spec-type','none']),dict(m,name='ngram',extra_args=['--spec-type','ngram-simple','--spec-ngram-simple-size-n','3','--spec-ngram-simple-size-m','8','--spec-ngram-simple-min-hits','1'])],max_requests=68,note='R33 N06 fixed N3 M8 minhits1 exact same Fusion, equivalence and speed only')
with out.open('x') as f:json.dump(p,f,sort_keys=True,indent=2)
PY
h=$(sha256sum "$O/eval-plan.json"|cut -d' ' -f1);echo PLAN "$h"
bash "$V/lease-step.sh" r33-n06-native-ngram-v1 gpu 20 --hold-akg-lock -- "$E" -I -B "$V/evaluate-models.py" "$O/eval-plan.json" "$h"
bash "$V/lease-step.sh" r33-n06-readback cpu 10 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 "$E" -B "$C/r33_n06_native_ngram.py"
sha256sum "$O/result.json"
