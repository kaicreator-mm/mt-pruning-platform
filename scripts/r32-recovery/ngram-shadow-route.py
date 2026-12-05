"""R32 M2b: held-out residual predictability from retained-route/hidden/short history.
Reuses original source-group split; target-informed projection is an oracle only.
"""
import pathlib as P,json,hashlib,struct,sys,collections as C
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from contextlib import ExitStack
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";H=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06";O=D/"ngram-fusion-structure-v1";OUT=D/"ngram-shadow-route-v1"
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
plan=rd(O/"plan.json","f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87");cap=rd(O/"capture-complete.json","ea20bd1502fe6ebbd9e0e4b0592f189eb4b3afd6ef2d56055e7cef34acf5b6b2");assert cap["plan_sha256"]==sha(O/"plan.json") and cap["model_sha256"]==plan["model_sha256"] and sha(O/"inputs.txt")==plan["input_sha256"] and len(cap["files"])==160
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
assert O.is_dir();OUT.mkdir(mode=0o700)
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
  bykeep=set(keep.tolist());missing={}
  for e in wanted:
   ix=torch.where(((ti==e)|(si==e)).any(1))[0];xx=x[ix];pre=prefix+f".experts.{e}"
   gate=get(pre+".gate_proj.weight");up=get(pre+".up_proj.weight");down=get(pre+".down_proj.weight")
   y=F.linear(F.silu(F.linear(xx,gate))*F.linear(xx,up),down)
   yy[ix]+=y*(tw[ix]*(ti[ix]==e)).sum(1)[:,None];zz[ix]+=y*(sw[ix]*(si[ix]==e)).sum(1)[:,None]
   if e not in bykeep:
    w=(tw[ix]*(ti[ix]==e)).sum(1)
    deleted[ix]+=y*w[:,None];assert (w>0).all();missing[e]=(ix.numpy().copy(),y.numpy().astype(np.float64),w.numpy().astype(np.float64))
   del gate,up,down,y
  X=x.numpy().astype(np.float64);Y=(yy-zz).numpy().astype(np.float64);T=yy.numpy().astype(np.float64)
  norm=np.linalg.norm(T,axis=1);assert (norm>0).all()
  obs=np.stack([r["tensors"][f"ffn_moe_out-{l}"] for r in rows])
  hf_gap=np.linalg.norm(obs-T,axis=1)/norm
  Delt=deleted.numpy().astype(np.float64);Mix=Y-Delt;zs=np.linalg.norm(zz.numpy().astype(np.float64),axis=1);assert (zs>0).all()
  Hx=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-30)
  # Original 128 router (small) provides shadow expert IDs and weights.
  # All original retained top8 are contained in K64 top8 at same h.
  for i in range(len(rows)):assert set(ti[i].tolist())&bykeep<=set(si[i].tolist())
  # Model the omitted expert output separately, normalized by retained aggregate norm.
  # Each expert namespace uses only fit-source outputs; no teacher hidden at runtime.
  def predict(train,target):
   pos={i:j for j,i in enumerate(target)};trset=set(train.tolist())
   pred={k:np.zeros((len(target),2048)) for k in ("mean","ngram","hidden")};coverage=C.Counter()
   for e,(ix,vec,weight) in missing.items():
    trainidx=[j for j,i in enumerate(ix) if i in trset];testidx=[j for j,i in enumerate(ix) if i in pos]
    if not testidx:continue
    for d in ("zh-my","my-zh"):
     tr=[j for j in trainidx if rows[ix[j]]["direction"]==d];te=[j for j in testidx if rows[ix[j]]["direction"]==d]
     if not te:continue
     coverage[d+"/expert_calls"]+=len(te)
     if len(tr)<6 or len({rows[ix[j]]["group"] for j in tr})<4:continue
     a=ix[tr];b=ix[te];B=vec[tr]/zs[a,None]
     mu=B.mean(0);_,_,V=np.linalg.svd(B,full_matrices=False);V=V[:16].T
     G=Hx[a]@Hx[a].T;reg=.1*np.trace(G)/len(a)
     hidden=((Hx[b]@Hx[a].T)@np.linalg.solve(G+reg*np.eye(len(a)),B@V))@V.T
     table=C.defaultdict(list)
     for j,g in enumerate(a):
      h=rows[g]["hist"]
      for k in range(1,min(3,len(h))+1):table[(k,tuple(h[-k:]))].append(j)
     for q,j in enumerate(te):
      g=ix[j];v=mu
      h=rows[g]["hist"]
      for k in range(min(3,len(h)),0,-1):
       hit=table.get((k,tuple(h[-k:])),[])
       if len({rows[a[t]]["group"] for t in hit})>=3:
        v=B[hit].mean(0);coverage[d+"/ngram_calls"]+=1;break
      scale=weight[j]*zs[g];i=pos[g]
      pred["mean"][i]+=scale*mu;pred["ngram"][i]+=scale*v;pred["hidden"][i]+=scale*hidden[q]
      coverage[d+"/supported_calls"]+=1
   return pred,dict(coverage)
  # Calibrate a bounded scalar for each deployable correction on fit-only group-out predictions.
  # Exact reroute term can be assembled using retained outputs and original routing scores.
  # The full omitted output is not available at deployment; use estimated D only.
  def corrections(p,idx):
   out={"reroute":Mix[idx]}
   for k,v in p.items():out[k+"_deleted"]=v;out[k+"_joint"]=Mix[idx]+v
   return out
  fg=sorted(fitgroups,key=lambda k:hashlib.sha256(("shadow-gate127:"+k).encode()).hexdigest());cv={}
  for f in range(4):
   vg=set(fg[f::4]);tr=np.array([i for i in fit if rows[i]["group"] not in vg]);va=np.array([i for i in fit if rows[i]["group"] in vg])
   pp,_=predict(tr,va)
   for k,v in corrections(pp,va).items():
    if k not in cv:cv[k]=np.zeros_like(Y)
    cv[k][va]=v
  alpha={}
  for d in ("zh-my","my-zh"):
   ix=np.array([i for i in fit if rows[i]["direction"]==d]);b=Y[ix]/zs[ix,None]
   for k,v in cv.items():
    a=v[ix]/zs[ix,None];alpha[d,k]=float(np.clip(np.sum(a*b)/max(1e-30,np.sum(a*a)),0,1))
  pp,coverage=predict(fit,test);corr=corrections(pp,test)
  for j,i in enumerate(test):
   d=rows[i]["direction"];den=norm[i];z=Y[i]
   err={"zero":float(np.linalg.norm(z)/den),"deleted_oracle":float(np.linalg.norm(Mix[i])/den),"reroute_oracle":float(np.linalg.norm(Delt[i])/den)}
   for k,v in corr.items():
    err[k]=float(np.linalg.norm(z-v[j])/den);err[k+"_gated"]=float(np.linalg.norm(z-alpha[d,k]*v[j])/den)
   results.append(dict(id=rows[i]["id"],group=rows[i]["group"],direction=d,step=rows[i]["step"],layer=l,errors=err))
  for d in ("zh-my","my-zh"):
   a=[r for r in results if r["layer"]==l and r["direction"]==d];ks=a[0]["errors"]
   groups0=sorted({r["group"] for r in a});delta={}
   rng=np.random.default_rng(127);ix=rng.integers(0,len(groups0),(10000,len(groups0)))
   for k in ks:
    if k.endswith("_gated"):
     v=np.array([np.mean([r["errors"][k]-r["errors"]["zero"] for r in a if r["group"]==g]) for g in groups0])
     delta[k]={"mean":float(v.mean()),"ci95":np.quantile(v[ix].mean(1),[.025,.975]).tolist()}
   summary[f"{l}/{d}"]={"positions":len(a),"source_groups":len(groups0),"mean_rel":{k:float(np.mean([r["errors"][k] for r in a])) for k in ks},"gates":{k:alpha[d,k] for k in corr},"coverage":{k.split("/")[-1]:v for k,v in coverage.items() if k.startswith(d+"/")},"paired_group_delta":delta}
  print("LAYER",l,"missing_experts",len(missing),"coverage",json.dumps(coverage),flush=True)
 print("RESULT",save(OUT/"result.json",{"status":"ACTUAL_SHADOW_ROUTER_EXPERT_NAMESPACED_MEMORY","capture_sha256":sha(O/"capture-complete.json"),"parent_structure_sha256":sha(O/"result.json"),"files":files,"tensor_hashes":used,"layers":list(layers),"fit_positions":len(fit),"holdout_positions":len(test),"summary":summary,"rows":results,"limits":"Same actual Fusion GGUF h and original HF FP32 local reference. Shadow router uses original128 routing scores, not removed expert computation; retained reroute M exact in local reference and requires retained expert outputs before aggregation. Per-expert mean/ngram or fixed rank16 hidden regression fit only by source groups, heldout output targets never used for prediction. Historical reference prefix, no runtime implementation or actual translation. Exact term oracles not deployable predictors. Missing support falls back zero. No additional expert pruning."}),json.dumps(summary),flush=True)
