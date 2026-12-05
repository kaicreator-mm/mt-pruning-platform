#!/bin/bash
set -euo pipefail
R=$HOME/.cache/mt-pruning; D=$R/r32-capability-recovery-v2; S=$D/ngram-shadow-sidecar-v1; O=$D/ngram-student-rollout-v1; V=$R/r30-k64-distill-v2; P=$HOME/miniconda3/envs/mt-pruning/bin/python; F=$R/r31-scale-training-v1/risk-frozen-v1/dataset-frozen
check(){ printf '%s  %s\n' "$1" "$2"|sha256sum -c; }
check 9ccad72832d489d2ced2933840ff1d907c426b0e04fd8cfe726ef9efcf51e4e5 "$D/ngram-student-rollout-capture"
check 116e6021c3790216acec5716cc9fe1c7b925f43d952bf91959322c1b883817fa "$D/ngram-shadow-decode-only-v1/result.json"
check f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87 "$D/ngram-fusion-structure-v1/plan.json"
check dbd4d332e159688cb734508dcceba94ec4643eb182692d4a1c8bfeaf2828d0e6 "$S/manifest.json"
check e22da81e6e3c4b4e8ce8cd1dd0eeb8748ca678fb49968a3b2f2345f364af4c13 "$S/layer-18.bin"
check 0f88fa22c974a9875f9fe0395fcfbb5588912053f4462ddea30a0c212212d1e2 "$S/layer-22.bin"
check b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d "$F/dataset-manifest.json"
check 81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018 "$F/train-lineage.jsonl"
check d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0 "$F/dev-lineage.jsonl"
check 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63 "$R/r31-k64-small-v1/flores-zhmy200.json"
M=$D/anchor-fusion-v1/k64-q4mp.gguf; check a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170 "$M"
"$P" -I -B - "$R" "$D" "$F" "$O" <<'PY'
import pathlib as P,json,hashlib,sys,regex,unicodedata as U
R,D,F,O=map(P.Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((D/"plan.json").read_text())
for n,h in old["runtime_hashes"].items():assert sha(R/"r28-flex/build/bin"/n)==h
prior=json.loads((D/"ngram-fusion-structure-v1/plan.json").read_text())["rows"];oldgroups={r["group"] for r in prior};oldsha={r["source_sha256"] for r in prior}
assert len(oldgroups)==160
tr=[json.loads(s) for s in (F/"train-lineage.jsonl").read_text().splitlines()];dv=[json.loads(s) for s in (F/"dev-lineage.jsonl").read_text().splitlines()]
assert len(tr)==2000 and len(dv)==400 and not {r["article"] for r in tr}&{r["article"] for r in dv}
def norm(s):return regex.sub(r"[\p{Z}\p{P}\p{C}]","",U.normalize("NFKC",s)).casefold()
native=json.loads((R/"r31-k64-small-v1/flores-zhmy200.json").read_text())["rows"];excluded={norm(r["source"]) for r in native}
trainnorm={norm(r["source"]) for r in tr};assert not trainnorm&{norm(r["source"]) for r in dv}
def eligible(a,d):
 return [r for r in a if r["direction"]==d and r["article"] not in oldgroups and r["source_sha256"] not in oldsha and norm(r["source"]) not in excluded and 1<=r["response_start"]<=512]
def ordered(a,salt):return sorted(a,key=lambda r:hashlib.sha256((salt+r["id"]).encode()).hexdigest())
rows=[]
# Fit: diverse length quantiles, 12/direction; no target contents in selection.
for d in ("zh-my","my-zh"):
 a=sorted(eligible(tr,d),key=lambda r:(r["response_start"],hashlib.sha256(("rollout-fit:"+r["id"]).encode()).hexdigest()))
 assert len(a)>=12
 for i in range(12):
  r=a[(2*i+1)*len(a)//24]
  rows.append(dict(id=r["id"],group=r["article"],direction=d,split="fit",source=r["source"],source_sha256=r["source_sha256"],prompt_ids=r["input_ids"][:r["response_start"]],cap=33))
# Holdout: source-only explicit numeric enrichment, 8/direction; no reference in prompt.
for d in ("zh-my","my-zh"):
 a=eligible(dv,d);num=ordered([r for r in a if regex.search(r"\p{Nd}",r["source"])],"rollout-held-num:");other=ordered([r for r in a if not regex.search(r"\p{Nd}",r["source"])],"rollout-held-other:")
 # 6 numeric +2 general per direction, or all available numeric if fewer
 n=min(6,len(num));assert len(other)>=8-n
 for r in num[:n]+other[:8-n]:
  rows.append(dict(id=r["id"],group=r["article"],direction=d,split="holdout",source=r["source"],source_sha256=r["source_sha256"],prompt_ids=r["input_ids"][:r["response_start"]],reference=r["target"],cap=640,numeric=bool(regex.search(r"\p{Nd}",r["source"]))))
assert len(rows)==40 and len({r["group"] for r in rows})==40 and not {r["group"] for r in rows}&oldgroups
# exact previously observed witnesses (first per direction from previous decode-only experiment)
a=json.loads((D/"ngram-shadow-decode-only-v1/result.json").read_text());p=json.loads((D/"ngram-shadow-decode-only-v1/plan.json").read_text())
for d in ("zh-my","my-zh"):
 r=next(r for r in a["rows"] if r["direction"]==d);pr=next(q for q in p["rows"] if q["id"]==r["id"])
 rows.append(dict(id=r["id"],direction=d,split="witness",prompt_ids=pr["prompt_ids"],cap=640,expected_tokens=r["modes"]["4"]["raw_tokens"],expected_finish=r["modes"]["4"]["finish"]))
O.mkdir(mode=0o700)
with (O/"inputs.txt").open("x") as f:
 f.write(str(len(rows))+"\n")
 for r in rows:
  f.write(f'{0 if r["direction"]=="zh-my" else 1} {len(r["prompt_ids"])} {r["cap"]}\n'+" ".join(map(str,r["prompt_ids"]))+"\n")
with (O/"plan.json").open("x") as f:json.dump({"rows":rows,"input_sha256":sha(O/"inputs.txt"),"limits":"24 new fit sources actual greedy prefixes, 16 source-only numeric-enriched heldout development sources complete generation, 2 historical witnesses; no reference-fed decode. Capture first up to 32 emitted-token hidden states, not entire trace. Distinct from original 160 groups by ID and exact source hash, frozen data split; no independent quality qualification."},f,sort_keys=True,ensure_ascii=False,indent=2)
print("PLAN",sha(O/"plan.json"),"INPUT",sha(O/"inputs.txt"),"numeric",sum(r.get("numeric",False) for r in rows),flush=True)
PY
export LD_LIBRARY_PATH="$R/r20-r1/conda/lib" CUDA_VISIBLE_DEVICES=0
rc=75
for attempt in 1 2 3 4 5 6; do
 test ! -e "$O/raw"
 if bash "$V/lease-step.sh" "r32-student-rollout-$attempt" gpu 40 --hold-akg-lock -- "$D/ngram-student-rollout-capture" "$M" "$S" "$O/inputs.txt" "$O/raw"; then rc=0; break; else rc=$?; fi
 if [ "$rc" -ne 75 ]; then exit "$rc"; fi
 sleep 30
done
test "$rc" -eq 0
"$P" -I -B - "$R" "$O" <<'PY'
import pathlib as P,json,hashlib,sys,struct,numpy as np
from tokenizers import Tokenizer
R,O=map(P.Path,sys.argv[1:]);p=json.loads((O/"plan.json").read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(q)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(q));rows=[];files={};w=[]
for i,r in enumerate(p["rows"]):
 f=O/"raw"/f"{i}.json";b=O/"raw"/f"{i}.bin";x=json.loads(f.read_text());d=0 if r["direction"]=="zh-my" else 1;assert x["direction"]==d and 1<=len(x["raw_tokens"])<=r["cap"] and x["captured"]==min(32,len(x["raw_tokens"])-1)
 for z in (f,b):files[str(z.relative_to(O))]=sha(z)
 raw=b.read_bytes();assert struct.unpack_from("<3I",raw)==(0x52333431,d,len(r["prompt_ids"]))
 pos=12
 for j in range(x["captured"]):
  step,t=struct.unpack_from("<Ii",raw,pos);pos+=8;assert step==j+1 and t==x["raw_tokens"][j]
  for l in (18,22):
   layer,=struct.unpack_from("<I",raw,pos);pos+=4;assert layer==l
   for n in (2048,2048,8,8,16384):
    k,=struct.unpack_from("<I",raw,pos);pos+=4;assert k==n
    v=np.frombuffer(raw,dtype="<f4",count=n,offset=pos);assert np.isfinite(v).all();pos+=n*4
 assert struct.unpack_from("<I",raw,pos)==(0xffffffff,) and pos+4==len(raw)
 if r["split"]=="witness":w.append(dict(id=r["id"],exact=x["raw_tokens"]==r["expected_tokens"] and x["finish"]==r["expected_finish"]))
 else:
  text=tok.decode(x["raw_tokens"][:-1] if x["finish"]=="stop" else x["raw_tokens"],skip_special_tokens=True)
  rows.append(dict(r,**x,text=text,trace_file=str(b.relative_to(O))))
assert len(rows)==40 and len(files)==84 and len(w)==2
with (O/"result.json").open("x") as f:json.dump({"status":"ACTUAL_STUDENT_GENERATED_DECODE_STATE_CAPTURE","plan_sha256":sha(O/"plan.json"),"files":files,"witness":w,"witness_exact":all(v["exact"] for v in w),"rows":rows,"limits":p["limits"]},f,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(O/"result.json"),"WITNESS",w,"positions",sum(r["captured"] for r in rows),flush=True)
PY
