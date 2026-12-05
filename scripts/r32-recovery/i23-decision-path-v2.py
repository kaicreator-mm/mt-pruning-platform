"""I23 source-bound decision-path baseline (not an independent test).
Prepare only frozen historical TRAIN paths, then consume actual no-hook
capture-wave logits. No model change, no optimization on native/dev."""
import pathlib as P,json,hashlib,struct,sys
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i23-decision-path-v2"
COUNTS={"zh-my/recovery":5,"zh-my/protection":2,"zh-my/diagnostic":1,"my-zh/recovery":5,"my-zh/protection":3}
MODELS={"teacher":("5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619",128),"fusion":("a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170",64)}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def put(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
def prepare(manifest):
 from tokenizers import Tokenizer
 p=rd(manifest);assert p["version"]==2 and p["expected_counts"]==COUNTS and len(p["rows"])==16
 data={}
 for name,rel in (("I01_train","i01-source-target-v1/train.jsonl"),("I10_retain","i10-retention-source-v1/retain.jsonl")):
  f=D/rel;assert sha(f)==p["source_pins"][name];data[name]={r["id"]:r for r in map(json.loads,f.read_text().splitlines())}
 tokfile=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(tokfile)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(tokfile))
 old=set(r["id"] for n,h in (("i03-task-path-v1","ef9f6fdcb0a70f179aedf094fb857d7c5ba42c56f661de026143280a3b5961ff"),("i14-cross-layer-new-source-v1","249ccb7ff79ea3243fb60dcb993f1eec33e00e87d698e58f4c789f81d8a59104")) for r in rd(D/n/"plan.json",h)["rows"])
 rows=[];ids=set();prefixes=set()
 for q in p["rows"]:
  r=data[q["origin"]][q["id"]];assert r["id"] not in old|ids;ids.add(r["id"])
  assert (r["source"],r["source_sha256"],r["direction"],r["target"])==(q["source"],q["source_sha256"],q["direction"],q["reference_path"])
  a,b=q["edit"]["from"],q["edit"]["to"];assert r["target"].count(a)==1 and r["target"].replace(a,b,1)==q["contrast_path"]
  aa,bb=[tok.encode(q[k],add_special_tokens=False).ids for k in ("reference_path","contrast_path")]
  assert tok.decode(aa)==q["reference_path"] and tok.decode(bb)==q["contrast_path"]
  n=next((i for i,(x,y) in enumerate(zip(aa,bb)) if x!=y),min(len(aa),len(bb)));assert n<min(len(aa),len(bb))
  prompt=r["input_ids"][:r["response_start"]]+aa[:n];assert len(prompt)+max(len(aa)-n,len(bb)-n)+1<=512
  key=hashlib.sha256(np.asarray(prompt,dtype="<i4").tobytes()).hexdigest();assert key not in prefixes;prefixes.add(key)
  for label,seq in (("reference",aa),("contrast",bb)):
   rows.append(dict(id=q["id"],direction=q["direction"],role=q["role"],kind=q["kind"],label=label,prompt=prompt,forced=seq[n:]+[120025],prefix_sha256=key))
 assert len(rows)==32 and len(ids)==16 and len(prefixes)==16
 assert all(sum(r["direction"]+"/"+r["role"]==key and r["label"]=="reference" for r in rows)==n for key,n in COUNTS.items())
 O.mkdir(mode=0o700)
 with (O/"inputs.txt").open("x") as f:
  f.write(str(len(rows))+"\n")
  for q in rows:f.write(f'{len(q["prompt"])} {len(q["forced"])}\n'+" ".join(map(str,q["prompt"]+q["forced"]))+"\n")
 print("PLAN",put(O/"plan.json",dict(rows=rows,manifest_sha256=sha(manifest),inputs_sha256=sha(O/"inputs.txt"),models=MODELS,limits=p["limits"])),flush=True)
def score_file(f,q,width):
 b=f.read_bytes();n=len(q["prompt"]);k=len(q["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,n,n+k,width,0)
 off=24;pos=0;lp=[];ranks=[];prefix_digest=hashlib.sha256()
 while True:
  a,=struct.unpack_from("<i",b,off);off+=4
  if a==-1:break
  c,nt=struct.unpack_from("<2i",b,off);off+=8;assert a==pos and nt==0 and c==(min(32,n-pos) if pos<n else 1);pos+=c
  v=np.frombuffer(b,dtype="<f4",count=120832,offset=off).astype(np.float64)
  if pos<=n:prefix_digest.update(b[off:off+120832*4])
  off+=120832*4;assert np.isfinite(v).all()
  if n<=pos<n+k:
   t=q["forced"][pos-n];z=v-v.max();lp.append(float(z[t]-np.log(np.exp(z).sum())));ranks.append(int((v>v[t]).sum())+1)
 assert off==len(b) and pos==n+k and len(lp)==k
 return dict(first=lp[0],suffix=sum(lp[1:-1]),eos=lp[-1],sequence=sum(lp),mean=sum(lp)/k,tokens=k,first_rank=ranks[0],prefix_logits_sha256=prefix_digest.hexdigest())
def analyze():
 p=rd(O/"plan.json");assert sha(O/"inputs.txt")==p["inputs_sha256"];files={};rows=[]
 for i in range(0,len(p["rows"]),2):
  a,b=p["rows"][i:i+2];assert a["id"]==b["id"] and a["label"]=="reference" and b["label"]=="contrast" and a["prompt"]==b["prompt"]
  result={}
  for arm,(_,width) in MODELS.items():
   ss=[]
   for j,q in ((i,a),(i+1,b)):
    f=O/arm/f"{j}-0.bin";files[str(f.relative_to(O))]=sha(f);ss.append(score_file(f,q,width))
   u,v=ss;assert u["prefix_logits_sha256"]==v["prefix_logits_sha256"],(a["id"],arm,"paired causal prefix logits mismatch")
   result[arm]=dict(reference=u,contrast=v,delta={k:u[k]-v[k] for k in ("first","suffix","eos","sequence","mean")})
   d=result[arm]["delta"];assert abs(d["sequence"]-d["first"]-d["suffix"]-d["eos"])<1e-8
  rows.append(dict(id=a["id"],direction=a["direction"],role=a["role"],kind=a["kind"],arms=result))
 assert len(files)==64
 summary={}
 for key,n in COUNTS.items():
  z=[r for r in rows if r["direction"]+"/"+r["role"]==key];assert len(z)==n
  summary[key]={arm:dict(n=len(z),first_positive=sum(r["arms"][arm]["delta"]["first"]>0 for r in z),sequence_positive=sum(r["arms"][arm]["delta"]["sequence"]>0 for r in z),mean_positive=sum(r["arms"][arm]["delta"]["mean"]>0 for r in z),first_sequence_disagree=sum((r["arms"][arm]["delta"]["first"]>0)!=(r["arms"][arm]["delta"]["sequence"]>0) for r in z)) for arm in MODELS}
 print("RESULT",put(O/"result.json",dict(status="ACTUAL_I23_FACT_ALIGNED_DECISION_PATH_BASELINE_V2",plan_sha256=sha(O/"plan.json"),files=files,rows=rows,summary=summary,limits=p["limits"]+" Canonical complete-path probability also has token length and wording bias; first/sequence/mean are separate diagnostics, not semantic correctness. No candidate promotion.")),json.dumps(summary),flush=True)
if __name__=="__main__":
 if sys.argv[1]=="prepare":prepare(P.Path(sys.argv[2]))
 elif sys.argv[1]=="analyze":analyze()
 else:raise ValueError("mode")
