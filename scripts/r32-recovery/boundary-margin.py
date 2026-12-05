"""R32: measure actual deployed target-token margins at corrected-path and first-divergence positions.
Same no-observer probe and prefix across three K64 MP models; diagnostic, not training.
"""
import pathlib as P,json,hashlib,sys,struct,statistics as S,math
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";W=D/"boundary-weighted-pilot-v1";F=D/"boundary-fact-probe-v1";O=D/"boundary-margin-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p):return json.loads(p.read_text())
def check(p,h):assert sha(p)==h,str(p)
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
 return sha(p)
models={"base":"de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d","ce":"e162e85133bf7f6f17fbcd12fdcb97c937c20b450ebc7a2043fa87937d334db7","boundary_ce":"49a2d3c4e5c92e8d9516b7cd322296f00cff853df81a16e5a01e0e51934c86ae"}
def prepare():
 check(W/"plan.json","095d91bc25873bdbb1da14f435bc5f6ca1f2c7b93097d50d699ca8d5b59a0182")
 check(F/"result.json","d8a6810322c34ef243ca7f317c4dabc0bc7c81d4b936b7f78cfa13e50dad30d9")
 p=rd(W/"plan.json");f=rd(F/"result.json");by={r["id"]:r for r in f["rows"] if r["scope"]=="trained_target"}
 out=[]
 for r in p["rows"]["train"]:
  if r["kind"]!="targeted":continue
  i=r["id"];q=by[i];s=r["response_start"];target=r["input_ids"][s:];focus=r["focus_indices"];lo=min(focus);hi=max(focus)+1
  assert focus==list(range(lo,hi)) and 0<=lo<hi<len(target) and target[-1]==120025
  divergences={}
  for m in models:
   a=q["base_tokens"] if m=="base" else q[m]["raw_tokens"]
   k=next((j for j,(x,y) in enumerate(zip(a,target)) if x!=y),min(len(a),len(target)))
   assert k<=len(target)
   divergences[m]={"index":k,"actual_token":a[k] if k<len(a) else None,"target_token":target[k] if k<len(target) else None}
  start=min([lo]+[v["index"] for v in divergences.values()]);end=hi
  assert start<end and s+end<=320
  out.append(dict(id=i,direction=r["direction"],prompt=r["input_ids"][:s+start],forced=target[start:end],response_start=s,offset=start,focus_indices=focus,first_divergence=divergences))
 assert len(out)==8 and set(by)=={r["id"] for r in out}
 O.mkdir(mode=0o700)
 with (O/"inputs.txt").open("x") as h:
  h.write(str(len(out))+"\n")
  for r in out:h.write(f'{len(r["prompt"])} {len(r["forced"])}\n'+" ".join(map(str,r["prompt"]+r["forced"]))+"\n")
 print("MARGIN_PLAN",save(O/"plan.json",{"status":"CORRECTED_PATH_MARGIN_DIAGNOSTIC_NOT_TRAINING","source_training_plan_sha256":sha(W/"plan.json"),"source_fact_result_sha256":sha(F/"result.json"),"input_sha256":sha(O/"inputs.txt"),"models":models,"rows":out,"limits":"Same partial-offload no-observer fixed-prefix probe, differs from all-GPU native free-generation runtime/chunking. First token divergence can be a valid paraphrase and is not itself a semantic error. Compare correct target path, focus span and common-prefix actual first difference, not claim of causal attribution. No optimizer."}),flush=True)
 print("INPUT",sha(O/"inputs.txt"),"POSITIONS",sum(len(r["forced"]) for r in out),flush=True)
def analyze():
 p=rd(O/"plan.json");assert p["models"]==models;check(O/"inputs.txt",p["input_sha256"])
 def trace(f,r):
  b=f.read_bytes();s=len(r["prompt"]);k=len(r["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,64,0)
  pos=0;o=24;out=[]
  while True:
   a=struct.unpack_from("<i",b,o)[0];o+=4
   if a==-1:break
   n,nt=struct.unpack_from("<2i",b,o);o+=8;assert a==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1);pos+=n
   x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4;assert np.isfinite(x).all()
   if pos>=s:out.append(x)
  assert pos==s+k and o==len(b) and len(out)==k+1
  return out[:-1]
 files={};rows=[]
 for i,r in enumerate(p["rows"]):
  a={}
  for m in models:
   f=O/m/f"{i}-0.bin";files[str(f.relative_to(O))]=sha(f);a[m]=trace(f,r)
  for j,k in enumerate(r["forced"]):
   idx=j+r["offset"];z={"id":r["id"],"direction":r["direction"],"index":idx,"focus":idx in r["focus_indices"],"target":k}
   for m in models:
    v=a[m][j];top=int(v.argmax());logp=float(v[k]-v.max()-np.log(np.exp(v-v.max()).sum()));d=r["first_divergence"][m];competitor=d["actual_token"] if idx==d["index"] else None
    z[m]={"target_logp":logp,"target_rank":int((v>v[k]).sum())+1,"target_minus_top_logit":float(v[k]-v[top]),"argmax":top,"at_free_first_difference":idx==d["index"],"actual_competitor":competitor,"target_minus_actual_competitor":float(v[k]-v[competitor]) if competitor is not None else None}
   rows.append(z)
 groups={}
 for d in ("zh-my","my-zh"):
  for m in models:
   a=[r[m] for r in rows if r["direction"]==d and r["focus"]];b=[r[m] for r in rows if r["direction"]==d and r[m]["at_free_first_difference"]]
   groups[d+"/"+m]={"focus_positions":len(a),"focus_nll":S.mean(-x["target_logp"] for x in a),"focus_rank1":sum(x["target_rank"]==1 for x in a),"first_difference_positions":len(b),"first_difference_margin":S.mean(x["target_minus_top_logit"] for x in b) if b else None}
 result={"status":"ACTUAL_CORRECTED_PATH_MARGIN_DIAGNOSTIC","plan_sha256":sha(O/"plan.json"),"files":files,"rows":rows,"groups":groups,"limits":p["limits"]}
 print("MARGIN_RESULT",save(O/"result.json",result),json.dumps(groups),flush=True)
 for r in p["rows"]:
  z=[x for x in rows if x["id"]==r["id"]];print("ROW",r["id"],json.dumps({"first_differences":r["first_divergence"],"focus":{m:{"nll":S.mean(-x[m]["target_logp"] for x in z if x["focus"]),"rank1":sum(x[m]["target_rank"]==1 for x in z if x["focus"])} for m in models},"first_common":{m:z[0][m] for m in models}}),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
