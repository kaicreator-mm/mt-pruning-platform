"""R32 M2: same-hidden residual N-gram predictability, source-disjoint split.
Reuses exact calibration traces and original HF computation, not cross-state subtraction.
"""
import pathlib as P,json,hashlib,struct,sys,collections as C
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from contextlib import ExitStack
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";H=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06";O=D/"ngram-residual-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
plan=rd(D/"plan.json","a011fedf8d08d01786d6c4a0b99db993788c3f8b826c21569dbf6d9afd18e9f6");cap=rd(D/"capture-complete.json","cfbea8eca945406a89a835d31c5288e9ca90d79f48eed1242fd0d712a71cf74d");assert cap["plan_sha256"]==sha(D/"plan.json")
rd(H/"config.json","1212e1c3d7e015085d58b14060130e966e94f143218ffcaedf660d8769b51aae")
idx=rd(H/"model.safetensors.index.json","b3313713c3788dc4d52f515ea8de5e63e5b05d3001883c152e4e3a18fe3b70c4")["weight_map"]
mask=rd(R/"r28-mask-design/out/mask-robust64.json","b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3");mask=mask.get("kept",mask)
layers=(18,22);rows=[];files={};split={}
# group reverse directions by original calibration index, if shared
group=lambda r:r["id"].split(":")[-1]
groups=sorted({group(r) for r in plan["rows"]},key=lambda k:hashlib.sha256(("r32-ngram-source-127:"+k).encode()).hexdigest())
fitgroups=set(groups[:(len(groups)+1)//2])
for i,r in enumerate(plan["rows"]):
 split[r["id"]]="fit" if group(r) in fitgroups else "holdout"
 # Teacher-side same h; use all 8 decode steps and first-response state.
 s=len(r["prompt_ids"]);f=D/"teacher"/f"{i}-1.bin";n=str(f.relative_to(D));h=sha(f);assert h==cap["files"][n]["sha256"];files[n]=h
 raw=f.read_bytes();assert struct.unpack_from("<6i",raw)==(0x52333231,120832,s,s+8,128,1)
 o=24;pos=0
 while True:
  a,=struct.unpack_from("<i",raw,o);o+=4
  if a==-1:break
  k,nt=struct.unpack_from("<2i",raw,o);o+=8;assert a==pos and nt==378 and k==(min(32,s-pos) if pos<s else 1);o+=120832*4;pos+=k
  wanted=pos>=s;z={}
  for _ in range(nt):
   ln,=struct.unpack_from("<i",raw,o);o+=4;tag=raw[o:o+ln].decode("ascii");o+=ln;cnt,=struct.unpack_from("<i",raw,o);o+=4
   if wanted and tag in {f"{t}-{l}" for l in layers for t in ("ffn_norm","ffn_moe_out","ffn_moe_topk")}:z[tag]=np.frombuffer(raw,dtype="<f4",count=cnt,offset=o).copy()
   o+=4*cnt
  if wanted:
   assert len(z)==6
   # remove fixed template by locating source delimiter, only source-side lexical ids.
   p=r["prompt_ids"];end=p.index(120007);start=p.index(63)+1;assert start<end
   src=p[start:end];hist=r["prefix"][:pos-s]
   rows.append(dict(id=r["id"],group=group(r),direction=r["direction"],split=split[r["id"]],step=pos-s,src=src,hist=hist,tensors=z))
 assert pos==s+8 and o==len(raw)
assert len(rows)==414
fit=np.array([i for i,r in enumerate(rows) if r["split"]=="fit"]);test=np.array([i for i,r in enumerate(rows) if r["split"]=="holdout"])
assert len(fit)>0 and len(test)>0 and not ({rows[i]["group"] for i in fit}&{rows[i]["group"] for i in test})
def grams(a):return {(k,tuple(a[i:i+k])) for k in (2,3,4) for i in range(len(a)-k+1)}
src=[grams(r["src"]) for r in rows];used={};results=[];summary={}
torch.set_num_threads(4);torch.set_num_interop_threads(1)
O.mkdir(mode=0o700)
with ExitStack() as st,torch.inference_mode():
 handles={}
 def get(key):
  n=idx[key]
  if n not in handles:handles[n]=st.enter_context(safe_open(str(H/n),framework="pt",device="cpu"))
  t=handles[n].get_tensor(key);used[key]=hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest();return t.float()
 for l in layers:
  prefix=f"model.layers.{l}.mlp";x=torch.from_numpy(np.stack([r["tensors"][f"ffn_norm-{l}"] for r in rows]))
  p=F.linear(x,get(prefix+".router.gate.weight")).sigmoid();sel=p+get(prefix+".expert_bias");keep=torch.tensor(mask[str(l)],dtype=torch.long)
  assert p.shape==(len(rows),128) and len(keep)==64
  ti=sel.topk(8,dim=1).indices;si=keep[sel[:,keep].topk(8,dim=1).indices]
  tw=p.gather(1,ti);tw=tw/tw.sum(1,keepdim=True)*2.826;sw=p.gather(1,si);sw=sw/sw.sum(1,keepdim=True)*2.826
  yy=torch.zeros_like(x);zz=torch.zeros_like(x);wanted=sorted(set(ti.flatten().tolist()+si.flatten().tolist()))
  for e in wanted:
   ix=torch.where(((ti==e)|(si==e)).any(1))[0];xx=x[ix];pre=prefix+f".experts.{e}"
   gate=get(pre+".gate_proj.weight");up=get(pre+".up_proj.weight");down=get(pre+".down_proj.weight")
   y=F.linear(F.silu(F.linear(xx,gate))*F.linear(xx,up),down)
   yy[ix]+=y*(tw[ix]*(ti[ix]==e)).sum(1)[:,None];zz[ix]+=y*(sw[ix]*(si[ix]==e)).sum(1)[:,None]
   del gate,up,down,y
  X=x.numpy().astype(np.float64);Y=(yy-zz).numpy().astype(np.float64);T=yy.numpy().astype(np.float64)
  norm=np.linalg.norm(T,axis=1);assert (norm>0).all()
  obs=np.stack([r["tensors"][f"ffn_moe_out-{l}"] for r in rows])
  hf_gap=np.linalg.norm(obs-T,axis=1)/norm
  scale=np.sqrt(np.mean(X[fit]**2));X=X/scale/np.sqrt(X.shape[1]);A=X[fit]/norm[fit,None];B=Y[fit]/norm[fit,None]
  _,sv,V=np.linalg.svd(B,full_matrices=False);V=V[:8].T;G=A@A.T;reg=.1*np.trace(G)/len(fit);W=A.T@np.linalg.solve(G+reg*np.eye(len(fit)),B@V);rank8=(X@W)@V.T
  # lookup support must have >=2 different training source groups; no target future.
  tables=C.defaultdict(list)
  for i in fit:
   r=rows[i]
   for k in range(1,min(3,len(r["hist"]))+1):tables[(r["direction"],k,tuple(r["hist"][-k:]))].append(i)
  rng=np.random.default_rng(127);shuffle={d:rng.permutation([i for i in fit if rows[i]["direction"]==d]) for d in ("zh-my","my-zh")};perm={}
  for d,ix in shuffle.items():perm.update(zip([i for i in fit if rows[i]["direction"]==d],ix.tolist()))
  def mean(ix,sh=False):
   q=np.array([perm[i] if sh else i for i in ix]);w=1/norm[q]**2;return np.sum(Y[q]*w[:,None],axis=0)/w.sum()
  def supported(ix):return len({rows[i]["group"] for i in ix})>=2
  for i in test:
   r=rows[i];d=r["direction"];dirfit=[j for j in fit if rows[j]["direction"]==d];assert dirfit
   base=mean(dirfit);p0=np.zeros(2048);pn=p0;ps=p0;sh=p0;hits=[];near=[]
   for k in range(min(3,len(r["hist"])),0,-1):
    cand=tables.get((d,k,tuple(r["hist"][-k:])),[])
    if supported(cand):hits=cand;pn=mean(cand);sh=mean(cand,True);break
   # retrieve source-similar rows of same decode step; source-only baseline
   cand=[]
   for j in dirfit:
    if rows[j]["step"]!=r["step"]:continue
    inter=len(src[i]&src[j]);union=len(src[i]|src[j]);v=inter/max(1,union)
    if inter>=2 and v>=.05:cand.append((v,j))
   near=[j for _,j in sorted(cand,key=lambda z:(-z[0],rows[z[1]]["id"]))[:4]]
   if supported(near):ps=mean(near)
   else:near=[]
   joint=[j for j in hits if len(src[i]&src[j])>=2 and len(src[i]&src[j])/max(1,len(src[i]|src[j]))>=.05]
   if not supported(joint):joint=[]
   pred={"zero":p0,"direction_mean":base,"rank8_hidden":rank8[i],"ngram":pn,"shuffled_ngram":sh,"source":ps,"joint":mean(joint) if joint else p0}
   errs={k:float(np.linalg.norm(Y[i]-v)/norm[i]) for k,v in pred.items()}
   results.append(dict(id=r["id"],group=r["group"],direction=d,step=r["step"],layer=l,errors=errs,ngram_hits=len(hits),source_hits=len(near),joint_hits=len(joint),hf_gap=float(hf_gap[i]),deleted_mass=float((tw[i]*~torch.isin(ti[i],keep)).sum()/2.826)))
  print("LAYER",l,"positions",len(rows),"experts",len(wanted),"fit",len(fit),"holdout",len(test),flush=True)
  for d in ("zh-my","my-zh"):
   a=[r for r in results if r["layer"]==l and r["direction"]==d]
   summary[f"{l}/{d}"]={"positions":len(a),"mean_rel":{k:float(np.mean([r["errors"][k] for r in a])) for k in a[0]["errors"]},"ngram_covered":sum(r["ngram_hits"]>0 for r in a),"source_covered":sum(r["source_hits"]>0 for r in a),"joint_covered":sum(r["joint_hits"]>0 for r in a),"hf_gap":float(np.mean([r["hf_gap"] for r in a])),"deleted_mass":float(np.mean([r["deleted_mass"] for r in a]))}
 print("RESULT",save(O/"result.json",{"status":"ACTUAL_SAME_HIDDEN_RESIDUAL_PREDICTABILITY","capture_sha256":sha(D/"capture-complete.json"),"files":files,"tensor_hashes":used,"layers":list(layers),"fit_groups":sorted(fitgroups),"holdout_groups":sorted(set(groups)-fitgroups),"fit_positions":len(fit),"holdout_positions":len(test),"summary":summary,"rows":results,"limits":"Original HF FP32 local computation at observed teacher GGUF h. 46 historical calibration prompts, group by calibration index (paired directions), not independent. Short target suffix n-gram and source grams may reflect byte-token patterns. Group means, shuffled key comparator, hidden rank8, no runtime or task claim."}),json.dumps(summary),flush=True)
