#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; O=$D/ffn-loop-first-nonfinite-v1; B=$R/r28-flex/build/bin; I=$D/ffn-loop-runtime-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 640e7bd9e2519ffe85bdfc4750fd0086cb32039ce35f337625f2b78adff9fc8c "$D/loop0-first-nonfinite"
check 6dfc190b266499c8c52528a472a2eb11b1b2e2503236b9b6409aa7e9bceda6bd "$I/libllama.so"
check 20875e121bec003ec67885b58fcf7d9ac040dd75e14d8113a9efdfd25a35a266 "$D/ffn-loop-actual-v1/plan.json"
check fea1cb89eb358f4800de9596624b3835e72a07f82bf896b0b96390d14bd9a960 "$D/ffn-loop-actual-v1/witness-result.json"
check 3dd51b2420737bcfe94d273058b392752e2fdd4cf8c64b003158963da3666718 "$D/ffn-loop-actual-v1/witness-loop.log"
M=$D/anchor-fusion-v1/k64-q4mp.gguf; check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
export LD_LIBRARY_PATH="$I:$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
if [ "${1:-}" != "execute" ]; then
 for attempt in 1 2 3 4 5 6; do
  test ! -e "$O"
  if bash "$V/lease-step.sh" "r32-loop0-nonfinite-$attempt" gpu 15 --hold-akg-lock -- /bin/bash "$0" execute; then exit 0; else rc=$?; fi
  test "$rc" -eq 75 || exit "$rc"; sleep 30
 done
 exit 75
fi
mkdir -m 700 "$O"
for arm in off-gpu loop-gpu loop-cpu; do
 mode=${arm%-*}; gpu=24; if [ "$arm" = loop-cpu ]; then gpu=0; fi
 MT_R32_FFN_LOOP_MODE="$mode" "$D/loop0-first-nonfinite" "$M" "$D/ffn-loop-actual-v1/witness.txt" "$O/$arm.jsonl" "$I/libllama.so" "$gpu" > "$O/$arm.log" 2>&1
done
"$P" -I -B - "$O" <<'PY'
import pathlib as P,json,hashlib,sys
O=P.Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();summary={};files={}
for arm in ("off-gpu","loop-gpu","loop-cpu"):
 p=O/(arm+".jsonl");a=[json.loads(l) for l in p.read_text().splitlines()]
 assert "terminal" in a[-1]
 bad=[r for r in a if r.get("nonfinite",0)>0]
 summary[arm]=dict(terminal=a[-1],first_nonfinite=bad[0] if bad else None,first_bad_logits=next((r for r in a if r.get("logits_nonfinite",0)>0),None),layer18_first_batch=[r for r in a if r.get("batch")==0 and r.get("name","").endswith("-18")])
 for f in (p,O/(arm+".log")):files[f.name]=sha(f)
with (O/"result.json").open("x") as f:json.dump(dict(status="ACTUAL_FIRST_NONFINITE_TRACE",summary=summary,files=files,limits="First historical witness only, matched off and loop with read-only hooks, CPU and partial-GPU contrast. Hook changes graph splitting, may mask no-hook failure. Diagnostic, not quality or root-cause proof."),f,indent=2,sort_keys=True)
print("RESULT",sha(O/"result.json"),json.dumps({k:{q:v[q] for q in ("terminal","first_nonfinite","first_bad_logits")} for k,v in summary.items()}))
PY
