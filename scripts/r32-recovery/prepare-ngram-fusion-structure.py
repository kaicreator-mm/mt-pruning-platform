"""Prepare source-disjoint Fusion hidden-state capture for residual transfer."""
import pathlib as P,json,hashlib,collections as C
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-fusion-structure-v1";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
m=rd(F/"dataset-manifest.json","b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d")
rows={}
for s,n in (("train",2000),("dev",400)):
 p=F/(s+"-lineage.jsonl");assert sha(p)==m["files"][p.name]["sha256"];rows[s]=[json.loads(x) for x in p.read_text().splitlines()];assert len(rows[s])==n
for k in ("id","article","source_sha256"):assert not ({r[k] for r in rows["train"]}&{r[k] for r in rows["dev"]})
p=rd(D/"ngram-memory-v1/plan.json","d143d052eb6f191d4eff05b2a290b127d12975ae5763a13687d312750a53bddc")
dev={r["id"]:r for r in rows["dev"]};out=[]
def item(r,split):
 s=r["response_start"];a=r["input_ids"];assert a[-1]==120025 and len(a[s:-1])>=1
 return {"id":r["id"],"direction":r["direction"],"group":r["article"],"source_sha256":r["source_sha256"],"split":split,"prompt_ids":a[:s],"prefix":a[s:-1][:8]}
for d in ("zh-my","my-zh"):
 a=sorted([r for r in rows["train"] if r["direction"]==d],key=lambda r:(len(r["input_ids"])-r["response_start"],hashlib.sha256(("r32-fusion-h:"+r["id"]).encode()).hexdigest()))
 for k in range(64):out.append(item(a[(2*k+1)*len(a)//128],"fit"))
 for r in p["rows"]:
  if r["direction"]==d:
   v=item(dev[r["id"]],"holdout");assert v["prompt_ids"]==r["prompt"] and v["prefix"]==r["forced"][:8];out.append(v)
assert len(out)==160 and len({r["id"] for r in out})==160
O.mkdir(mode=0o700)
with (O/"inputs.txt").open("x") as f:
 f.write(str(len(out))+"\n")
 for r in out:f.write(f'{len(r["prompt_ids"])} {len(r["prefix"])}\n'+" ".join(map(str,r["prompt_ids"]+r["prefix"]))+"\n")
print("PLAN",save(O/"plan.json",{"status":"FUSION_STUDENT_HIDDEN_TRANSFER_CAPTURE","rows":out,"model_sha256":"a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170","input_sha256":sha(O/"inputs.txt"),"dataset_manifest_sha256":sha(F/"dataset-manifest.json"),"limits":"128 train sources plus 32 prior dev sources, exact disjoint source/article/id, first up to8 reference tokens, actual Fusion on-hook partial-offload. No dev fitting or model update."}),"INPUT",sha(O/"inputs.txt"),"POSITIONS",sum(1+len(r["prefix"]) for r in out),flush=True)
