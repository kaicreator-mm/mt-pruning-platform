"""I11: first-divergence routing on four already adjudicated TRAIN paths.
Reuse I03 unhooked logits; capture only missing hooked prefix evidence.
Cross-state correlations, not expert causality or a mask admission."""
import pathlib as P,hashlib,json,sys,struct,collections
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";S=D/"i03-task-path-v1";O=D/"i11-task-route-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def put(p,x):
 with p.open("x") as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
 return sha(p)
MODELS={"teacher":["5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619",128],"AF":["a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170",64]}
def prepare():
 p=rd(S/"plan.json","ef9f6fdcb0a70f179aedf094fb857d7c5ba42c56f661de026143280a3b5961ff")
 r=rd(S/"result.json","fc2ba7b5b71a9848b09f0e3b2a294031fd63a77082cd5ae2e0aa4c6737e859f3")
 rows=[]
 for i in range(0,8,2):
  a,b=p["rows"][i:i+2]
  assert a["id"]==b["id"] and a["label"]=="correct" and b["label"]=="contrast" and a["prompt"]==b["prompt"]
  assert a["forced"][0]!=b["forced"][0]
  old={}
  for m in MODELS:
   n=f"{m}/{i}-0.bin"; assert sha(S/n)==r["files"][n];old[m]=r["files"][n]
  rows.append(dict(id=a["id"],direction=a["direction"],kind=a["kind"],index=i,prompt=a["prompt"],correct=a["forced"][0],wrong=b["forced"][0],old_hashes=old))
 assert len(rows)==4
 O.mkdir(mode=0o700)
 with (O/"inputs.txt").open("x") as f:
  f.write("4\n")
  for q in rows:f.write(f'{len(q["prompt"])} 1\n'+" ".join(map(str,q["prompt"]+[q["correct"]]))+"\n")
 print("PLAN",put(O/"plan.json",dict(rows=rows,models=MODELS,input_sha256=sha(O/"inputs.txt"),source_result_sha256=sha(S/"result.json"),limits="Four train sources at same first-divergence prefix; new on-hook only. No native/dev training, no mask or parameter change.")),flush=True)
def trace(p,prompt,total,width,on):
 b=p.read_bytes(); assert struct.unpack_from("<6i",b)==(0x52333231,120832,prompt,total,width,on)
 o=24;pos=0;out=[]
 def ints(n):
  nonlocal o
  a=struct.unpack_from("<"+"i"*n,b,o);o+=4*n;return a
 def fl(n):
  nonlocal o
  a=np.frombuffer(b,dtype="<f4",count=n,offset=o).astype(np.float64);o+=4*n;assert np.isfinite(a).all();return a
 while True:
  a,=ints(1)
  if a==-1:break
  n,nt=ints(2);assert a==pos and n==(min(32,prompt-pos) if pos<prompt else 1) and nt==(378 if on else 0)
  x=fl(120832);ts={}
  for _ in range(nt):
   k,=ints(1);name=b[o:o+k].decode("ascii");o+=k;cnt,=ints(1);assert name not in ts;ts[name]=fl(cnt)
  pos+=n
  if pos<=prompt:out.append((pos-1,x,ts))
 assert pos==total and o==len(b) and out[-1][0]==prompt-1
 return out
def kl(a,b):
 a=a-a.max();a=a-np.log(np.exp(a).sum());b=b-b.max();b=b-np.log(np.exp(b).sum());return float(np.sum(np.exp(a)*(a-b)))
def analyze():
 p=rd(O/"plan.json");assert sha(O/"inputs.txt")==p["input_sha256"]
 old=rd(S/"plan.json","ef9f6fdcb0a70f179aedf094fb857d7c5ba42c56f661de026143280a3b5961ff")
 mask=rd(R/"r28-mask-design/out/mask-robust64.json","b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3");mask=mask.get("kept") or mask
 files={};details=[];margins=[];pre=[]
 for i,q in enumerate(p["rows"]):
  n=len(q["prompt"]); a=old["rows"][q["index"]]; assert a["prompt"]==q["prompt"]
  cap={}; off={}
  for m,(_,w) in MODELS.items():
   f=O/m/f"{i}-1.bin";files[str(f.relative_to(O))]=sha(f);cap[m]=trace(f,n,n+1,w,1)
   f=S/m/f'{q["index"]}-0.bin';assert sha(f)==q["old_hashes"][m];off[m]=trace(f,n,n+len(a["forced"]),w,0)
   assert [v[0] for v in cap[m]]==[v[0] for v in off[m]]
  margin={}
  for m in MODELS:
   x=off[m][-1][1];y=cap[m][-1][1]
   margin[m]={"off_correct_minus_wrong":float(x[q["correct"]]-x[q["wrong"]]),"on_correct_minus_wrong":float(y[q["correct"]]-y[q["wrong"]]),"observer_kl":kl(x,y),"argmax_match":bool(x.argmax()==y.argmax())}
  margins.append(dict(id=q["id"],kind=q["kind"],direction=q["direction"],models=margin))
  for t,s in zip(cap["teacher"],cap["AF"]):
   assert t[0]==s[0];tt,ss=t[2],s[2];last=t[0]==n-1
   for l in range(1,48):
    k=str(l);kept=mask[k];assert len(kept)==64 and len(set(kept))==64
    ids=list(map(int,tt["ffn_moe_topk-"+k]));sw=list(map(int,ss["ffn_moe_topk-"+k]));si=[kept[x] for x in sw];w=tt["ffn_moe_weights_scaled-"+k];v=ss["ffn_moe_weights_scaled-"+k]
    assert len(set(ids))==len(set(si))==8 and np.isclose(sum(w),2.826,atol=1e-4) and np.isclose(sum(v),2.826,atol=1e-4)
    removed=[dict(expert=e,weight=float(ww),fraction=float(ww/sum(w))) for e,ww in zip(ids,w) if e not in kept]
    item=dict(id=q["id"],direction=q["direction"],kind=q["kind"],position=t[0],layer=l,teacher_ids=ids,student_original_ids=si,removed=removed,removed_mass=float(sum(r["fraction"] for r in removed)),overlap=len(set(ids)&set(si)),hidden_relative=float(np.linalg.norm(tt["ffn_norm-"+k]-ss["ffn_norm-"+k])/max(np.linalg.norm(tt["ffn_norm-"+k]),1e-30)))
    if last:details.append(item)
    else:pre.append(item)
 assert len(details)==188 and len(files)==8
 groups=[]
 for l in range(1,48):
  x=[r for r in details if r["layer"]==l]
  groups.append(dict(layer=l,mean_removed_mass=float(np.mean([r["removed_mass"] for r in x])),sources_positive=sum(r["removed_mass"]>0 for r in x),min_removed_mass=min(r["removed_mass"] for r in x),mean_overlap=float(np.mean([r["overlap"] for r in x]))))
 groups.sort(key=lambda x:(-x["mean_removed_mass"],x["layer"]))
 recurrent={}
 for x in details:
  for e in x["removed"]:
   key=f'{x["layer"]}:{e["expert"]}';recurrent.setdefault(key,[]).append([x["id"],e["fraction"]])
 repeat=[dict(layer_expert=k,sources=len(v),mean_fraction=float(np.mean([x[1] for x in v])),rows=v) for k,v in recurrent.items() if len(v)>=2]
 repeat.sort(key=lambda x:(-x["sources"],-x["mean_fraction"],x["layer_expert"]))
 out=dict(status="ACTUAL_I11_FIRST_DIVERGENCE_ROUTE_OBSERVATION",plan_sha256=sha(O/"plan.json"),files=files,margins=margins,layer_summary=groups,recurrent_deleted=repeat,first_divergence=details,earlier_prefill=pre,limits="4 selected training paths; teacher Q4 vs student MP and different hidden states. Removed route weight is not causal contribution, recurrent deletion is hypothesis only, no new mask/quality qualification.")
 print("RESULT",put(O/"result.json",out),json.dumps({"margins":margins,"top_layers":groups[:8],"recurrent_deleted":repeat[:8]}),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
