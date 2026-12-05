"""Post-I06 mechanism diagnosis. Reuse I03 Fusion/K128 path scores.
Score only the two newly trained/deployed arms on the same eight frozen paths.
This is a training-source mechanistic diagnostic, not a new quality panel.
"""
import hashlib,json,pathlib as P,struct,sys
import numpy as np
R=P.Path.home()/".cache/mt-pruning"
D=R/"r32-capability-recovery-v2"
OLD=D/"i03-task-path-v1"
O=D/"i08-path-effect-v1"
PLAN="ef9f6fdcb0a70f179aedf094fb857d7c5ba42c56f661de026143280a3b5961ff"
OLD_RESULT="fc2ba7b5b71a9848b09f0e3b2a294031fd63a77082cd5ae2e0aa4c6737e859f3"
PAIRED="127c7655359309cf8e870359ee687ff1c2d42717e68ca995133f90e9461ca828"
MODELS={
 "ce":("a778e8f97a1d5d79fcf1aaad47d05953fd09e8e34509bca7198476bffe7a6028","21f4a2b5f14417223aa96f0bc99ba8f6e89a36f0878d8f76974363cba0bef6b5","e900bfff75d719ce80291042e88c070dacf0ec6cd0dec608cc82b10abdf3065a"),
 "contrast":("a18a390e8dcb5397e3aaf72e0f4fcb7fb51dad13436c5554c53803f3bdf8f501","200f3736fec8a47e7bce576a2aba301ed40def18b0de32ffbcdc9debda4407bc","7a8dfc59261ab13e843cf1ad83c25a7bc7497d0a92e352812d2a767750e6d38c")}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)
 return sha(p)
def parse(f,row):
 b=f.read_bytes();s=len(row["prompt"]);k=len(row["forced"])
 assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,64,0)
 pos=0;o=24;lp=[];rank=[]
 while True:
  a,=struct.unpack_from("<i",b,o);o+=4
  if a==-1:break
  n,nt=struct.unpack_from("<2i",b,o);o+=8
  assert a==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1)
  pos+=n
  x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64)
  o+=120832*4;assert np.isfinite(x).all()
  if s<=pos<s+k:
   t=row["forced"][pos-s];z=x-x.max();lp.append(float(z[t]-np.log(np.exp(z).sum())));rank.append(int((x>x[t]).sum())+1)
 assert pos==s+k and o==len(b) and len(lp)==k
 return dict(logp=sum(lp),first=lp[0],suffix=sum(lp[1:-1]),eos=lp[-1],first_rank=rank[0],tokens=k)
def margin(c,w):
 return dict(sum=c["logp"]-w["logp"],mean=c["logp"]/c["tokens"]-w["logp"]/w["tokens"],first=c["first"]-w["first"],suffix=c["suffix"]-w["suffix"],eos=c["eos"]-w["eos"])
def prepare():
 p=rd(OLD/"plan.json",PLAN);assert sha(OLD/"inputs.txt")==p["input_sha256"]
 old=rd(OLD/"result.json",OLD_RESULT);assert old["plan_sha256"]==PLAN and len(old["paths"])==8
 quality=rd(D/"i06-matched-evaluation-v1/paired-result.json",PAIRED)
 assert all(quality["summary"]["native"][d]["arms"][a]["corpus_chrf_pp"]<quality["summary"]["native"][d]["arms"]["fusion"]["corpus_chrf_pp"] for d in ("zh-my","my-zh") for a in MODELS)
 assert len(p["rows"])==8
 for a,(model,export,train) in MODELS.items():
  r=rd(D/f"i05-{a}-v2/export-result.json",export)
  assert r["output_sha256"]==model and r["training_result_sha256"]==train
  assert sha(D/f"i05-{a}-v2/k64-q4mp.gguf")==model
 O.mkdir(mode=0o700)
 print("PLAN",save(O/"plan.json",dict(original_plan_sha256=PLAN,original_result_sha256=OLD_RESULT,quality_sha256=PAIRED,input_sha256=p["input_sha256"],models=MODELS,rows=8,new_captures=16,limits="Four training-source pairs only. Fixed same canonical paths; cumulative and mean logp not semantic equivalence-class probability. No new training or native quality inference.")),flush=True)
def analyze():
 p=rd(OLD/"plan.json",PLAN);old=rd(OLD/"result.json",OLD_RESULT);assert sha(OLD/"inputs.txt")==p["input_sha256"]
 own=rd(O/"plan.json");assert own["original_plan_sha256"]==PLAN and own["original_result_sha256"]==OLD_RESULT and own["quality_sha256"]==PAIRED and own["models"]=={a:list(v) for a,v in MODELS.items()}
 rows=[];files={}
 for i,(r,b) in enumerate(zip(p["rows"],old["paths"])):
  assert (r["id"],r["label"],r["kind"])==(b["id"],b["label"],b["kind"])
  scores={"fusion":b["scores"]["AF"],"teacher":b["scores"]["teacher"]}
  for arm in MODELS:
   f=O/arm/f"{i}-0.bin";files[str(f.relative_to(O))]=sha(f);scores[arm]=parse(f,r)
  assert all(v["tokens"]==len(r["forced"]) for v in scores.values())
  rows.append(dict(id=r["id"],kind=r["kind"],direction=r["direction"],label=r["label"],scores=scores))
 pairs=[]
 # Existing training step1 observations are pre-update; step2 is not.
 ce=rd(D/"i05-ce-v2/result.json",MODELS["ce"][2])
 ct=rd(D/"i05-contrast-v2/result.json",MODELS["contrast"][2])
 first={}
 for d in ("zh-my","my-zh"):
  a=ce["terms"][0];b=ct["terms"][0]
  assert a["ce"][d]["id"]==b["ce"][d]["id"]
  assert a["contrast"][d]==b["contrast"][d]
  x=a["contrast"][d];first[a["ce"][d]["id"]]=x["correct"]-x["wrong"]
 for c,w in zip(rows[::2],rows[1::2]):
  assert c["id"]==w["id"] and c["label"]=="correct" and w["label"]=="contrast"
  m={a:margin(c["scores"][a],w["scores"][a]) for a in c["scores"]}
  p=dict(id=c["id"],kind=c["kind"],direction=c["direction"],margins=m,contrast_minus_ce={k:m["contrast"][k]-m["ce"][k] for k in m["ce"]},contrast_minus_fusion={k:m["contrast"][k]-m["fusion"][k] for k in m["ce"]})
  if c["id"] in first:p["training_bridge_preupdate_mean"]=first[c["id"]];p["training_minus_fusion_mean"]=first[c["id"]]-m["fusion"]["mean"]
  pairs.append(p)
 assert len(files)==16 and len(pairs)==4
 out=dict(status="ACTUAL_I08_MATCHED_PATH_EFFECT_DIAGNOSTIC",plan_sha256=sha(O/"plan.json"),original_result_sha256=OLD_RESULT,files=files,paths=rows,pairs=pairs,limits=own["limits"]+" NF4 first-step vs deployed MP difference includes runtime/representation; no unique quantization causality. No post-update NF4 claims.")
 print("RESULT",save(O/"result.json",out),json.dumps(pairs,ensure_ascii=False),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
