#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; S=$D/ngram-shadow-sidecar-v1; O=$D/ngram-shadow-layer-decode-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python; A=$D/ngram-student-rollout-v1
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 58518d5cba1003666e0c5c79e37cbe5627432d979ec794fc1f50550ab31a1bc8 "$D/ngram-shadow-layer-decode"
check ae34947ee8c677dffc864c017225ab81047c7d69502e30855b63265d9a44fe09 "$A/result.json"
check 152cec1c86e84ff89eaac68d92ab8b1363508dd9acf1d782775877cb674888f9 "$A/plan.json"
check dbd4d332e159688cb734508dcceba94ec4643eb182692d4a1c8bfeaf2828d0e6 "$S/manifest.json"
check e22da81e6e3c4b4e8ce8cd1dd0eeb8748ca678fb49968a3b2f2345f364af4c13 "$S/layer-18.bin"
check 0f88fa22c974a9875f9fe0395fcfbb5588912053f4462ddea30a0c212212d1e2 "$S/layer-22.bin"
M=$D/anchor-fusion-v1/k64-q4mp.gguf; check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
"$P" -I -B - "$R" "$D" "$A" "$O" <<'PY'
import pathlib as P,json,hashlib,sys
R,D,A,O=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
x=json.loads((A/"result.json").read_text());assert x["witness_exact"] and len(x["files"])==84
for k,h in x["files"].items():assert sha(A/k)==h
old=json.loads((D/"plan.json").read_text())
for n,h in old["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
rows=[dict(r,direction={0:"zh-my",1:"my-zh"}[r["direction"]],witness=0) for r in x["rows"] if r["split"]=="holdout"];assert len(rows)==16 and len({r["id"] for r in rows})==16
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];assert len(a)==8
 min(a,key=lambda r:r["id"])["witness"]=1
O.mkdir(mode=0o700)
with (O/"inputs.txt").open("x") as f:
 f.write(str(len(rows))+"\n")
 for r in rows:
  f.write(f'{0 if r["direction"]=="zh-my" else 1} {len(r["prompt_ids"])} {r["witness"]}\n'+" ".join(map(str,r["prompt_ids"]))+"\n")
with (O/"plan.json").open("x") as f:json.dump({"rows":rows,"input_sha256":sha(O/"inputs.txt"),"source_result_sha256":sha(A/"result.json"),"modes":{"4":"observe","5":"L18+L22","6":"L18","7":"L22"},"limits":"16 source-only numeric-enriched development sources, 48 new correction requests plus two same-observer witnesses; no gate tuning. Baseline reused only if witnesses exact, all modes decode-only observation, no prompt observation. Not independent quality qualification."},f,ensure_ascii=False,sort_keys=True,indent=2)
print("PLAN",sha(O/"plan.json"),"INPUT",sha(O/"inputs.txt"),flush=True)
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
rc=75
for attempt in 1 2 3 4 5 6; do
 test ! -e "$O/raw"
 if bash "$V/lease-step.sh" "r32-layer-decode-$attempt" gpu 40 --hold-akg-lock -- "$D/ngram-shadow-layer-decode" "$M" "$S" "$O/inputs.txt" "$O/raw"; then rc=0; break; else rc=$?; fi
 if [ "$rc" -ne 75 ]; then exit "$rc"; fi
 sleep 30
done
test "$rc" -eq 0
"$P" -I -B - "$R" "$O" <<'PY'
import pathlib as P,json,hashlib,sys,numpy as np
from tokenizers import Tokenizer
from sacrebleu.metrics import CHRF
R,O=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads((O/"plan.json").read_text());q=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(q)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(q));metric=CHRF(word_order=2)
rows=[];files={};w=[]
for i,r in enumerate(p["rows"]):
 v={"4":dict(text=r["text"],raw_tokens=r["raw_tokens"],finish=r["finish"],sentence_chrf=metric.sentence_score(r["text"],[r["reference"]]).score)}
 for m in ([4,5,6,7] if r["witness"] else [5,6,7]):
  f=O/"raw"/f"{i}-{m}.json";files[str(f.relative_to(O))]=sha(f);x=json.loads(f.read_text());assert x["mode"]==m and x["direction"]==(0 if r["direction"]=="zh-my" else 1) and x["positions"]==2*(len(x["raw_tokens"])-1)
  assert 1<=len(x["raw_tokens"])<=640 and x["finish"] in ("stop","length")
  if m==4:
   w.append(dict(id=r["id"],exact=x["raw_tokens"]==r["raw_tokens"] and x["finish"]==r["finish"]));continue
  text=tok.decode(x["raw_tokens"][:-1] if x["finish"]=="stop" else x["raw_tokens"],skip_special_tokens=True)
  v[str(m)]=dict(x,text=text,sentence_chrf=metric.sentence_score(text,[r["reference"]]).score)
 rows.append(dict(id=r["id"],direction=r["direction"],source=r["source"],reference=r["reference"],modes=v))
assert len(files)==50 and len(w)==2 and len(rows)==16
summary={}
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];assert len(a)==8;z={}
 for k in ("4","5","6","7"):
  v=[r["modes"][k] for r in a];z[k]={"corpus_chrf":metric.corpus_score([r["text"] for r in v],[[r["reference"] for r in a]]).score,"sentence_mean":float(np.mean([r["sentence_chrf"] for r in v])),"length":sum(r["finish"]=="length" for r in v),"changed":sum(r["raw_tokens"]!=q["modes"]["4"]["raw_tokens"] for r,q in zip(v,a))}
 rng=np.random.default_rng(127);ix=rng.integers(0,len(a),(10000,len(a)));comp={}
 for u,v in (("6","4"),("7","4"),("5","4"),("5","6"),("5","7")):
  q=np.array([r["modes"][u]["sentence_chrf"]-r["modes"][v]["sentence_chrf"] for r in a]);comp[u+"-"+v]={"mean":float(q.mean()),"ci95":np.quantile(q[ix].mean(1),[.025,.975]).tolist()}
 summary[d]={"modes":z,"comparisons":comp}
with (O/"result.json").open("x") as f:json.dump({"status":"ACTUAL_LAYER_SELECTIVE_DECODE_ONLY_TRANSLATION_DIAGNOSTIC","witness_exact":all(r["exact"] for r in w),"witness":w,"plan_sha256":sha(O/"plan.json"),"files":files,"summary":summary,"rows":rows,"limits":p["limits"]+" Witness mismatch holds historical baseline comparisons."},f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(O/"result.json"),json.dumps(summary),"WITNESS",w,flush=True)
PY
