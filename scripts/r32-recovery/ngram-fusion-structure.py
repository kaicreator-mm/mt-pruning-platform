"""R32 M2b: held-out residual predictability from retained-route/hidden/short history.
Reuses original source-group split; target-informed projection is an oracle only.
"""
import pathlib as P,json,hashlib,struct,sys,collections as C
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from contextlib import ExitStack
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";H=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06";O=D/"ngram-fusion-structure-v1"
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
plan=rd(O/"plan.json","f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87");cap=rd(O/"capture-complete.json");assert cap["plan_sha256"]==sha(O/"plan.json") and cap["model_sha256"]==plan["model_sha256"] and sha(O/"inputs.txt")==plan["input_sha256"] and len(cap["files"])==160
rd(H/"config.json","1212e1c3d7e015085d58b14060130e966e94f143218ffcaedf660d8769b51aae")
idx=rd(H/"model.safetensors.index.json","b3313713c3788dc4d52f515ea8de5e63e5b05d3001883c152e4e3a18fe3b70c4")["weight_map"]
mask=rd(R/"r28-mask-design/out/mask-robust64.json","b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3");mask=mask.get("kept",mask)
layers=(18,22);rows=[];files={};split={}
# group reverse directions by original calibration index, if shared
group=lambda r:r["group"]
groups=sorted({group(r) for r in plan["rows"]})
fitgroups={group(r) for r in plan["rows"] if r["split"]=="fit"}
holdgroups={group(r) for r in plan["rows"] if r["split"]=="holdout"}
assert len(fitgroups)==128 and len(holdgroups)==32 and not fitgroups&holdgroups
for i,r in enumerate(plan["rows"]):
 split[r["id"]]=r["split"]
 # Teacher-side same h; use all 8 decode steps and first-response state.
 s=len(r["prompt_ids"]);kprefix=len(r["prefix"]);f=O/"fusion"/f"{i}-1.bin";n=str(f.relative_to(D));h=sha(f);assert h==cap["files"][n]["sha256"];files[n]=h
 raw=f.read_bytes();assert struct.unpack_from("<6i",raw)==(0x52333231,120832,s,s+kprefix,64,1)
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
 assert pos==s+kprefix and o==len(raw)
assert len(rows)==1439
fit=np.array([i for i,r in enumerate(rows) if r["split"]=="fit"]);test=np.array([i for i,r in enumerate(rows) if r["split"]=="holdout"])
assert len(fit)>0 and len(test)>0 and not ({rows[i]["group"] for i in fit}&{rows[i]["group"] for i in test})
def grams(a):return {(k,tuple(a[i:i+k])) for k in (2,3,4) for i in range(len(a)-k+1)}
src=[grams(r["src"]) for r in rows];used={};results=[];summary={}
torch.set_num_threads(4);torch.set_num_interop_threads(1)
assert O.is_dir()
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
  yy=torch.zeros_like(x);zz=torch.zeros_like(x);deleted=torch.zeros_like(x);wanted=sorted(set(ti.flatten().tolist()+si.flatten().tolist()))
  bykeep=set(keep.tolist())
  for e in wanted:
   ix=torch.where(((ti==e)|(si==e)).any(1))[0];xx=x[ix];pre=prefix+f".experts.{e}"
   gate=get(pre+".gate_proj.weight");up=get(pre+".up_proj.weight");down=get(pre+".down_proj.weight")
   y=F.linear(F.silu(F.linear(xx,gate))*F.linear(xx,up),down)
   yy[ix]+=y*(tw[ix]*(ti[ix]==e)).sum(1)[:,None];zz[ix]+=y*(sw[ix]*(si[ix]==e)).sum(1)[:,None]
   if e not in bykeep:deleted[ix]+=y*(tw[ix]*(ti[ix]==e)).sum(1)[:,None]
   del gate,up,down,y
  X=x.numpy().astype(np.float64);Y=(yy-zz).numpy().astype(np.float64);T=yy.numpy().astype(np.float64)
  norm=np.linalg.norm(T,axis=1);assert (norm>0).all()
  obs=np.stack([r["tensors"][f"ffn_moe_out-{l}"] for r in rows])
  hf_gap=np.linalg.norm(obs-T,axis=1)/norm
  # Separate missing expert output from changed retained-expert mixture.
  # Both measured on the same *student* hidden input, original HF weights.
  Delt=deleted.numpy().astype(np.float64);Mix=Y-Delt
  assert np.allclose(Y,Delt+Mix,atol=1e-9)
  zs=np.linalg.norm(zz.numpy().astype(np.float64),axis=1);assert (zs>0).all()
  route=np.zeros((len(rows),64),dtype=np.float64);by={int(k):j for j,k in enumerate(keep.tolist())}
  for i in range(len(rows)):
   for e,w in zip(si[i].tolist(),sw[i].tolist()):route[i,by[e]]=w/2.826
  Hx=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-30);Rx=route/np.maximum(np.linalg.norm(route,axis=1,keepdims=True),1e-30)
  K=.5*(Hx@Hx.T)+.5*(Rx@Rx.T)
  # Fixed rank64, compare representation ceilings at rank8/64, not a search.
  def fitpred(train,test):
   B=Y[train]/zs[train,None];_,sv,V=np.linalg.svd(B,full_matrices=False);V=V[:64].T
   G=K[np.ix_(train,train)];reg=.1*np.trace(G)/len(train)
   pred=((K[np.ix_(test,train)]@np.linalg.solve(G+reg*np.eye(len(train)),B@V))@V.T)*zs[test,None]
   return pred,V,sv
  fg=sorted(fitgroups,key=lambda k:hashlib.sha256(("gate127:"+k).encode()).hexdigest());cv=np.zeros_like(Y)
  for f in range(4):
   vg=set(fg[f::4]);tr=np.array([i for i in fit if rows[i]["group"] not in vg]);va=np.array([i for i in fit if rows[i]["group"] in vg]);cv[va]=fitpred(tr,va)[0]
  alpha={}
  for d in ("zh-my","my-zh"):
   ix=np.array([i for i in fit if rows[i]["direction"]==d]);a=cv[ix]/zs[ix,None];b=Y[ix]/zs[ix,None];alpha[d]=float(np.clip(np.sum(a*b)/max(1e-30,np.sum(a*a)),0,1))
  pred,V,sv=fitpred(fit,test);v8=V[:,:8]
  o8=(Y[test]@v8)@v8.T;o64=(Y[test]@V)@V.T
  # Exact term-only oracles illustrate whether missing expert contribution
  # or retained rerouting is the relevant restoration target.
  for j,i in enumerate(test):
   r=rows[i];d=r["direction"];z=Y[i];den=norm[i]
   err={"zero":float(np.linalg.norm(z)/den),"rank64":float(np.linalg.norm(z-pred[j])/den),"rank64_gated":float(np.linalg.norm(z-alpha[d]*pred[j])/den),"basis8_oracle":float(np.linalg.norm(z-o8[j])/den),"basis64_oracle":float(np.linalg.norm(z-o64[j])/den),"deleted_only_oracle":float(np.linalg.norm(Mix[i])/den),"reroute_only_oracle":float(np.linalg.norm(Delt[i])/den)}
   cos=float(np.dot(Delt[i],Mix[i])/max(1e-30,np.linalg.norm(Delt[i])*np.linalg.norm(Mix[i])))
   results.append(dict(id=r["id"],group=r["group"],direction=d,step=r["step"],layer=l,errors=err,term_cosine=cos,student_observed_vs_hf64=float(np.linalg.norm(obs[i]-zz[i].numpy())/max(1e-30,zs[i])),deleted_mass=float((tw[i]*~torch.isin(ti[i],keep)).sum()/2.826)))
  print("LAYER",l,len(rows),"experts",len(wanted),flush=True)
  for d in ("zh-my","my-zh"):
   a=[r for r in results if r["layer"]==l and r["direction"]==d]
   summary[f"{l}/{d}"]={"positions":len(a),"mean_rel":{k:float(np.mean([r["errors"][k] for r in a])) for k in a[0]["errors"]},"gate":alpha[d],"fit_energy8":float(np.sum(sv[:8]**2)/max(1e-30,np.sum(sv**2))),"fit_energy64":float(np.sum(sv[:64]**2)/max(1e-30,np.sum(sv**2))),"term_cosine":float(np.mean([r["term_cosine"] for r in a])),"student_hf_gap":float(np.mean([r["student_observed_vs_hf64"] for r in a]))}
 print("RESULT",save(O/"result.json",{"status":"ACTUAL_FUSION_HIDDEN_RESIDUAL_STRUCTURE","capture_sha256":sha(O/"capture-complete.json"),"files":files,"tensor_hashes":used,"layers":list(layers),"fit_groups":sorted(fitgroups),"holdout_groups":sorted(set(groups)-fitgroups),"fit_positions":len(fit),"holdout_positions":len(test),"summary":summary,"rows":results,"limits":"Actual Fusion GGUF on-hook h, 128 frozen train sources and 32 disjoint dev sources; original HF FP32 local computation with retained mask; reference-prefix, quantization gap; target-informed oracles not deployable; fixed split/rank64; no runtime memory or task gain claim."}),json.dumps(summary),flush=True)
