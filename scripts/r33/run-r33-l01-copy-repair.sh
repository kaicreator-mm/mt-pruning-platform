#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; B=$R/r28-flex/build/bin; I=$D/ffn-loop-runtime-v1; V=$R/r30-k64-distill-v2; C=$R/r33-code-v3; P=$HOME/miniconda3/envs/mt-pruning/bin/python; O=$R/r33-evidence-v1/l01-copy-repair-v1; M=$D/anchor-fusion-v1/k64-q4mp.gguf; W=$D/ffn-loop-actual-v1/witness.txt
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 7a040e9b6d79f553d556e76bdad9ad78843acef1eec824d8e8ac997e57b2000a "$V/lease-step.sh"
check 4a614c429dd597083690bbc64a68409ed721b13a43fe552aae068adeba0b26f8 "$D/loop0-greedy"
check 64d4c64ce114499426b77909600e50730d19c5a712a27426c587cf56179e2a12 "$D/loop0-expert-slot"
check 3be3b138e9b2b96abd8a9afa17260b1f44f98f8c63df4fca5fff9a9ce0d62a6e "$W"
check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
if [ "${1:-}" != execute ]; then
  bash "$V/lease-step.sh" r33-l01-copy-build cpu 15 --hold-akg-lock -- /usr/bin/env CUDA_VISIBLE_DEVICES="" "$P" -B "$C/r33_l01_copy_repair.py"
  test -s "$O/build-result.json"
  bash "$V/lease-step.sh" r33-l01-copy-witness gpu 20 --hold-akg-lock -- /bin/bash "$0" execute
  exit
fi
"$P" -I -B - "$O" <<'PY'
import pathlib as P,hashlib,json,sys
p=P.Path(sys.argv[1]);r=json.loads((p/'build-result.json').read_text())
assert hashlib.sha256((p/'libllama.so').read_bytes()).hexdigest()==r['library_sha256']
PY
export LD_LIBRARY_PATH="$O:$B:$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
# Observer control and two original no-hook witnesses. Same loop graph, same model, same input.
MT_R32_FFN_LOOP_MODE=off "$D/loop0-greedy" "$M" "$W" "$O/off" "$O/libllama.so" >"$O/off.log" 2>&1
MT_R32_FFN_LOOP_MODE=loop "$D/loop0-expert-slot" "$M" "$W" "$O/loop-trace.jsonl" "$O/libllama.so" 24 >"$O/loop-trace.log" 2>&1
MT_R32_FFN_LOOP_MODE=loop "$D/loop0-greedy" "$M" "$W" "$O/loop" "$O/libllama.so" >"$O/loop.log" 2>&1
"$P" -I -B - "$O" "$D/ffn-loop-actual-v1" <<'PY'
import pathlib as P,hashlib,json,sys
o,p=map(P.Path,sys.argv[1:]);sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
trace=[json.loads(l) for l in (o/'loop-trace.jsonl').read_text().splitlines()]
assert trace[-1]=={'terminal':'finite_prefix','pos':32}
assert all(r.get('nonfinite',0)==0 and r.get('logits_nonfinite',0)==0 for r in trace)
for name in ('ffn_moe_gate-18','ffn_moe_up-18','ffn_moe_down-18'):
 assert len([r for r in trace if r.get('name')==name])==2
rows=[]
for i in range(2):
 f=lambda arm:json.loads((o/arm/f'{i}.json').read_text())
 old=json.loads((p/'witness-off'/f'{i}.json').read_text())
 original=json.loads((p/'witness-original'/f'{i}.json').read_text())
 off,loop=f('off'),f('loop')
 assert off['raw_tokens']==old['raw_tokens']==original['raw_tokens'] and off['finish']==old['finish']==original['finish']
 rows.append(dict(i=i,off_tokens=len(off['raw_tokens']),loop_tokens=len(loop['raw_tokens']),loop_finish=loop['finish'],off_equal=True,off_prefill_ms=off['prefill_ms'],loop_prefill_ms=loop['prefill_ms'],off_decode_ms=off['decode_ms'],loop_decode_ms=loop['decode_ms']))
files={str(f.relative_to(o)):sha(f) for f in [o/'loop-trace.jsonl',o/'loop-trace.log',o/'off.log',o/'loop.log',*(o/'off').glob('*.json'),*(o/'loop').glob('*.json')]}
result=dict(status='ACTUAL_SCOPED_LOOP_COPY_REPAIR_WITNESSES',rows=rows,trace_records=len(trace),files=files,limits='2 historical witnesses, partial GPU offload24, top8 fixed, gamma .25, no-hook finite generation and off parity only; not L02 matched quality/cost, not top4 or full Transformer loop')
with (o/'witness-result.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True)
print('WITNESS_RESULT',sha(o/'witness-result.json'),json.dumps(result),flush=True)
PY
