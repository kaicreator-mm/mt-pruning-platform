"""R32 M2b: held-out residual predictability from retained-route/hidden/short history.
Reuses original source-group split; target-informed projection is an oracle only.
"""
import pathlib as P,json,hashlib,struct,sys,collections as C
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from contextlib import ExitStack
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";H=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06";O=D/"ngram-route-residual-v1"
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
  # Only information available to K64 at the local input: retained normalized
  # routing distribution, hidden vector, causal target history, direction/step.
  # Teacher target residual used solely as fit label, never as inference key.
  route=np.zeros((len(rows),64),dtype=np.float64)
  by={int(k):j for j,k in enumerate(keep.tolist())}
  for i in range(len(rows)):
   for e,w in zip(si[i].tolist(),sw[i].tolist()):route[i,by[e]]=w/2.826
  Hx=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-30)
  Rx=route/np.maximum(np.linalg.norm(route,axis=1,keepdims=True),1e-30)
  # Binary hashed suffix features, deterministic; same direction, no future tokens.
  hist=np.zeros((len(rows),256),dtype=np.float64)
  for i,r in enumerate(rows):
   for k in range(1,min(3,len(r["hist"]))+1):
    b=json.dumps([r["direction"],r["hist"][-k:]],separators=(",",":")).encode()
    j=int.from_bytes(hashlib.sha256(b).digest()[:4],"little")%256;hist[i,j]+=1
  hist/=np.maximum(np.linalg.norm(hist,axis=1,keepdims=True),1e-30)
  dr=np.array([[int(r["direction"]=="zh-my"),int(r["direction"]=="my-zh")] for r in rows],dtype=float)
  # Unit-norm kernels; route x hidden can condition response on expert combination.
  kh=Hx@Hx.T;kr=Rx@Rx.T;kn=hist@hist.T;kd=dr@dr.T
  kernels={"hidden":kh,"route":kr,"route_hidden":.5*kh+.5*kr,"conditional":kd*(.4*kh+.3*kr+.2*kh*kr+.1*kn)}
  def predict(train,target):
   # Fit normalized residual basis and regress normalized residual. Scale output
   # using the *retained* routed output norm (available without teacher).
   zscale=np.linalg.norm(zz.numpy().astype(np.float64),axis=1)
   assert (zscale>0).all()
   B=Y[train]/zscale[train,None]
   _,sv,V=np.linalg.svd(B,full_matrices=False);V=V[:8].T
   out={}
   for name,K in kernels.items():
    Kt=K[np.ix_(train,train)];reg=.1*np.trace(Kt)/len(train)
    q=np.linalg.solve(Kt+reg*np.eye(len(train)),B@V)
    out[name]=((K[np.ix_(target,train)]@q)@V.T)*zscale[target,None]
   return out,V,float(np.sum(sv[:8]**2)/max(1e-30,np.sum(sv**2)))
  # 4-fold group-out calibration of a single scalar shrinkage gate per predictor.
  # Fit gate from out-of-fold predictions only. No use of held-out teacher norms.
  fg=sorted(fitgroups,key=lambda k:hashlib.sha256(("gate127:"+k).encode()).hexdigest())
  foldpred={k:np.zeros_like(Y) for k in kernels};witness=[]
  for fold in range(4):
   vg=set(fg[fold::4]);tr=np.array([i for i in fit if rows[i]["group"] not in vg]);va=np.array([i for i in fit if rows[i]["group"] in vg]);assert len(tr) and len(va)
   pp,_,_=predict(tr,va);witness.extend(va.tolist())
   for k,v in pp.items():foldpred[k][va]=v
  assert sorted(witness)==sorted(fit.tolist())
  # Gate calibrated independently for both directions, bounded [0,1]. Relative
  # squared-error fit uses retained norm only; evaluation uses teacher norm.
  zs=np.linalg.norm(zz.numpy().astype(np.float64),axis=1)
  alpha={}
  for d in ("zh-my","my-zh"):
   ix=np.array([i for i in fit if rows[i]["direction"]==d]);assert len(ix)
   for k in kernels:
    a=foldpred[k][ix]/zs[ix,None];b=Y[ix]/zs[ix,None]
    alpha[d,k]=float(np.clip(np.sum(a*b)/max(np.sum(a*a),1e-30),0,1))
  pp,V,energy=predict(fit,test)
  oracle=(Y[test]@V)@V.T # uses held-out target: representation ceiling only
  # Full held-out target-informed optimal scale on predictor direction: ceiling only.
  for j,i in enumerate(test):
   d=rows[i]["direction"];zero=np.linalg.norm(Y[i])/norm[i]
   e={"zero":float(zero),"rank8_basis_oracle":float(np.linalg.norm(Y[i]-oracle[j])/norm[i])}
   for k in kernels:
    v=pp[k][j];a=alpha[d,k];e[k]=float(np.linalg.norm(Y[i]-v)/norm[i]);e[k+"_gated"]=float(np.linalg.norm(Y[i]-a*v)/norm[i])
   results.append(dict(id=rows[i]["id"],group=rows[i]["group"],direction=d,step=rows[i]["step"],layer=l,errors=e,hf_gap=float(hf_gap[i]),deleted_mass=float((tw[i]*~torch.isin(ti[i],keep)).sum()/2.826)))
  print("LAYER",l,"positions",len(rows),"experts",len(wanted),"fit",len(fit),"holdout",len(test),"rank8_fit_energy",energy,flush=True)
  for d in ("zh-my","my-zh"):
   a=[r for r in results if r["layer"]==l and r["direction"]==d];ks=a[0]["errors"]
   # Source-group balanced relative errors and paired differences; no independent quality claim.
   g={g:[r for r in a if r["group"]==g] for g in sorted({r["group"] for r in a})}
   z=np.array([[np.mean([r["errors"][k] for r in v]) for k in ks] for v in g.values()])
   summary[f"{l}/{d}"]={"positions":len(a),"groups":len(g),"mean_rel":{k:float(np.mean([r["errors"][k] for r in a])) for k in ks},"group_balanced":dict(zip(ks,z.mean(0).tolist())),"gate":{k:alpha[d,k] for k in kernels},"rank8_fit_energy":energy,"hf_gap":float(np.mean([r["hf_gap"] for r in a]))}
 print("RESULT",save(O/"result.json",{"status":"ACTUAL_RETAINED_ROUTE_CONDITIONAL_RESIDUAL_PREDICTION","capture_sha256":sha(D/"capture-complete.json"),"files":files,"tensor_hashes":used,"layers":list(layers),"fit_groups":sorted(fitgroups),"holdout_groups":sorted(set(groups)-fitgroups),"fit_positions":len(fit),"holdout_positions":len(test),"summary":summary,"rows":results,"limits":"Same historical teacher-side h and original HF FP32 local reference; retained route and retained output norm are computed on same h. No student-side runtime result. Fixed kernels and rank8 basis, gate calibrated only via group-out fit folds. Oracle uses held-out label only for representation ceiling. No learned Engram deployment, no independent task or further pruning claim."}),json.dumps(summary),flush=True)
