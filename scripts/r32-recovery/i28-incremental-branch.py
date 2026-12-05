"""I28 one-token reciprocal intervention, original incremental history, diagnostic only."""
import pathlib as P,json,hashlib,sys,math
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";W=D/"i27-incremental-witness-v1";O=D/"i28-incremental-branch-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_bytes())
def dump(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
def prepare():
 p=read(W/"plan.json","4a7cd817470bc67267fa4ead47d1af264ef8a4e608b9f9eecbe93f995bd8fac2")
 z=read(W/"result.json","4ba915b18e6367e7cf6c39b29ee9b24cfcf2892864bd614a6f60e44241162996")
 assert len(z["rows"])==6 and all(r["exact"] for r in z["rows"])
 assert all(sha(W/n)==h for n,h in z["files"].items())
 for arm,h in p["inputs"].items():assert sha(W/(arm+".txt"))==h
 cases={"direct-dev:zh-my:298":115,"direct-dev:zh-my:866":67}
 out={a:[] for a in ("ce","first")}
 for id,k in cases.items():
  a,b=(next(r for r in p["rows"][arm] if r["id"]==id) for arm in out)
  assert a["prompt"]==b["prompt"] and a["expected"][:k]==b["expected"][:k] and a["expected"][k]!=b["expected"][k]
  for arm,r,other in (("ce",a,b),("first",b,a)):
   for path,h in r["files"].items():assert sha(R/path)==h
   for route,tok in (("natural",-1),("self",r["expected"][k]),("swap",other["expected"][k])):
    out[arm].append(dict(id=id,branch=k,route=route,forced=tok,prompt=r["prompt"],expected=r["expected"],expected_finish=r["finish"],historical_files=r["files"]))
 O.mkdir(mode=0o700)
 for arm,rs in out.items():
  assert len(rs)==6
  with (O/(arm+".txt")).open("x") as f:f.write(str(len(rs))+"\n"+"".join(f"{len(r['prompt'])} {len(r['expected'])} {r['branch']} {r['forced']}\n"+" ".join(map(str,r["prompt"]+r["expected"]))+"\n" for r in rs))
 dump(O/"plan.json",dict(status="I28_INCREMENTAL_RECIPROCAL_DIAGNOSTIC_ONLY",rows=out,models=p["models"],inputs={a:sha(O/(a+".txt")) for a in out},limits="Two exposed native200 cases, no training. Natural and self-forced full path equality required on each model and source before swap causal interpretation. Same original prefill and incremental decode, one token choice only. EOS is not semantic recovery."))
 print("I28_PLAN",sha(O/"plan.json"),flush=True)
def repeat(ids):
 best=None
 for k in range(1,33):
  n=0
  for j in range(k,len(ids)):
   n=n+1 if ids[j]==ids[j-k] else 0
   if n>=3*k:
    copies=(n+k)//k;covered=copies*k
    if best is None or covered>best["covered"]:best=dict(start=j-n-k+1,period=k,copies=copies,covered=covered)
 return best
def analyze():
 p=read(O/"plan.json");files={};out={}
 tp=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(tp)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(tp))
 for arm,rs in p["rows"].items():
  assert sha(O/(arm+".txt"))==p["inputs"][arm] and {f.name for f in (O/arm).glob("*.json")}=={f"{i}.json" for i in range(6)}
  for i,r in enumerate(rs):
   f=O/arm/f"{i}.json";z=read(f);files[str(f.relative_to(O))]=sha(f)
   ids=z["raw_tokens"];steps=z["steps"];k=r["branch"];assert len(ids)==len(steps)<=640
   for j,s in enumerate(steps):
    assert s["position"]==j and s["selected"]==ids[j]
    assert all(math.isfinite(s[t]) and s[t]>=0 for t in ("selected_gap","top2_gap"))
    force=j==k and r["forced"]>=0
    assert s["forced"]==force and s["selected"]==(r["forced"] if force else s["argmax"])
    if j<=k:assert s["argmax"]==r["expected"][j]
   assert z["interventions"]==sum(s["forced"] for s in steps)
   assert z["expected_count"]==len(r["expected"])
   lcp=0
   for a,b in zip(ids,r["expected"]):
    if a!=b:break
    lcp+=1
   assert lcp==z["matched"]
   exact=not z["mismatch"] and ids==r["expected"] and z["eos"]==(r["expected_finish"]=="eos")
   qualified=not z["mismatch"] and len(ids)>k and z["interventions"]==int(r["forced"]>=0)
   assert not qualified or (z["eos"]==(ids[-1]==120025) and (z["eos"] or len(ids)==640))
   out.setdefault(r["id"],{}).setdefault(arm,{})[r["route"]]=dict(exact=exact,qualified=qualified,matched=lcp,finish="eos" if z["eos"] else "mismatch" if z["mismatch"] else "length",tokens=len(ids),branch_step=steps[k] if len(steps)>k else None,repeat=repeat(ids),raw_tokens=ids,text=tok.decode(ids[:-1] if z["eos"] else ids,skip_special_tokens=False))
 rows=[]
 for id,arms in out.items():
  gate=all(v["natural"]["exact"] and v["self"]["exact"] and v["swap"]["qualified"] for v in arms.values())
  rows.append(dict(id=id,controls_pass=gate,arms=arms))
 dump(O/"result.json",dict(status="I28_ACTUAL_INCREMENTAL_BRANCH_DIAGNOSTIC",rows=rows,files=files,plan_sha256=sha(O/"plan.json"),limits=p["limits"]))
 print("I28_RESULT",sha(O/"result.json"),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
