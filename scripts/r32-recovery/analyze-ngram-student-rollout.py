"""Evaluate previously fitted expert sidecar on actual student-generated decode states.
Then fit a small layer/direction correction coefficient on new fit groups only.
Separate original-HF same-hidden reference from actual GGUF retained mixture.
No teacher targets or references in runtime selection. No model mutation.
"""
import pathlib as P,json,hashlib,struct,collections as C
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from contextlib import ExitStack
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-student-rollout-v1";S=D/"ngram-shadow-sidecar-v1";OUT=D/"ngram-student-rollout-local-v1";H=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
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
p=rd(O/"plan.json","152cec1c86e84ff89eaac68d92ab8b1363508dd9acf1d782775877cb674888f9");cap=rd(O/"result.json","ae34947ee8c677dffc864c017225ab81047c7d69502e30855b63265d9a44fe09")
assert cap["plan_sha256"]==sha(O/"plan.json") and cap["witness_exact"] and len(cap["rows"])==40 and len(cap["files"])==84
for k,v in cap["files"].items():assert sha(O/k)==v
orig=rd(D/"ngram-shadow-route-v1/result.json","1c579a1913cf60afa53a4beee3455626aa3945df176e3d2056ed55ea370a106b");oldhash=orig["tensor_hashes"]
rd(S/"manifest.json","dbd4d332e159688cb734508dcceba94ec4643eb182692d4a1c8bfeaf2828d0e6")
idx=rd(H/"model.safetensors.index.json","b3313713c3788dc4d52f515ea8de5e63e5b05d3001883c152e4e3a18fe3b70c4")["weight_map"]
mask=rd(R/"r28-mask-design/out/mask-robust64.json","b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3");mask=mask.get("kept",mask)
layerhash={18:"e22da81e6e3c4b4e8ce8cd1dd0eeb8748ca678fb49968a3b2f2345f364af4c13",22:"0f88fa22c974a9875f9fe0395fcfbb5588912053f4462ddea30a0c212212d1e2"}
def side(l):
 f=S/f"layer-{l}.bin";assert sha(f)==layerhash[l];b=f.read_bytes();magic,version,ll,h,n=struct.unpack_from("<5I",b);assert (magic,version,ll,h)==(0x52335343,1,l,2048);o=20
 def take(n,d):
  nonlocal o
  x=np.frombuffer(b,dtype=d,count=n,offset=o).copy();o+=x.nbytes;return x
 keep=take(64,"<i4");router=take(128*2048,"<f4").reshape(128,2048);bias=take(128,"<f4");g=take(6,"<f4");experts={}
 for _ in range(n):
  d,e,r=struct.unpack_from("<3I",b,o);o+=12
  assert 0<=d<=1 and e not in keep and 1<=r<=16 and (d,e) not in experts
  experts[d,e]=(take(2048*r,"<f4").reshape(2048,r).astype(np.float64),take(2048*r,"<f4").reshape(2048,r).astype(np.float64))
 assert o==len(b) and np.array_equal(keep,np.asarray(mask[str(l)]))
 return keep,router,bias,g,experts
rows=[]
for r0 in cap["rows"]:
 r=dict(r0,direction={0:"zh-my",1:"my-zh"}[r0["direction"]])
 assert r["split"] in ("fit","holdout")
 b=(O/r["trace_file"]).read_bytes();d=0 if r["direction"]=="zh-my" else 1
 assert struct.unpack_from("<3I",b)==(0x52333431,d,len(r["prompt_ids"]));o=12
 for j in range(r["captured"]):
  st,t=struct.unpack_from("<Ii",b,o);o+=8;assert st==j+1 and t==r["raw_tokens"][j];z={}
  for l in (18,22):
   ll,=struct.unpack_from("<I",b,o);o+=4;assert ll==l
   for name,n in zip(("h","out","ids","w","weighted"),(2048,2048,8,8,16384)):
    k,=struct.unpack_from("<I",b,o);o+=4;assert k==n
    z[l,name]=np.frombuffer(b,dtype="<f4",count=n,offset=o).copy();o+=4*n
  rows.append(dict(id=r["id"],group=r["group"],direction=r["direction"],split=r["split"],step=st,z=z))
 assert struct.unpack_from("<I",b,o)==(0xffffffff,) and o+4==len(b)
fit=np.array([i for i,r in enumerate(rows) if r["split"]=="fit"]);test=np.array([i for i,r in enumerate(rows) if r["split"]=="holdout"])
assert {r["group"] for r in cap["rows"] if r["split"]=="fit"}.isdisjoint({r["group"] for r in cap["rows"] if r["split"]=="holdout"})
assert len(fit)>0 and len(test)>0
torch.set_num_threads(4);torch.set_num_interop_threads(1);summary={};details=[];used={}
OUT.mkdir(mode=0o700)
with ExitStack() as st,torch.inference_mode():
 handles={}
 def get(k):
  n=idx[k]
  if n not in handles:handles[n]=st.enter_context(safe_open(str(H/n),framework="pt",device="cpu"))
  x=handles[n].get_tensor(k);h=hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
  if k in oldhash:assert h==oldhash[k],k
  used[k]=h;return x.float()
 for l in (18,22):
  keep,router,bias,gates,models=side(l);prefix=f"model.layers.{l}.mlp";x=torch.from_numpy(np.stack([r["z"][l,"h"] for r in rows]))
  rw=get(prefix+".router.gate.weight");rb=get(prefix+".expert_bias")
  assert np.array_equal(rw.numpy(),router) and np.array_equal(rb.numpy(),bias)
  p=F.linear(x,rw).sigmoid();sel=p+rb;tk=torch.tensor(keep,dtype=torch.long)
  ti=sel.topk(8,dim=1).indices;si=tk[sel[:,tk].topk(8,dim=1).indices]
  tw=p.gather(1,ti);tw=tw/tw.sum(1,keepdim=True)*2.826;sw=p.gather(1,si);sw=sw/sw.sum(1,keepdim=True)*2.826
  yy=torch.zeros_like(x);zz=torch.zeros_like(x);deleted=torch.zeros_like(x);bykeep=set(keep.tolist())
  wanted=sorted(set(ti.flatten().tolist()+si.flatten().tolist()))
  for e in wanted:
   ix=torch.where(((ti==e)|(si==e)).any(1))[0];xx=x[ix];pre=prefix+f".experts.{e}"
   a=get(pre+".gate_proj.weight");b=get(pre+".up_proj.weight");c=get(pre+".down_proj.weight")
   y=F.linear(F.silu(F.linear(xx,a))*F.linear(xx,b),c)
   w=(tw[ix]*(ti[ix]==e)).sum(1);yy[ix]+=y*w[:,None];zz[ix]+=y*(sw[ix]*(si[ix]==e)).sum(1)[:,None]
   if e not in bykeep:deleted[ix]+=y*w[:,None]
   del a,b,c,y
  X=x.numpy().astype(np.float64);T=yy.numpy().astype(np.float64);Z=zz.numpy().astype(np.float64);DH=deleted.numpy().astype(np.float64)
  norm=np.linalg.norm(T,axis=1);zn=np.linalg.norm(Z,axis=1)
  actual=np.stack([r["z"][l,"out"] for r in rows]).astype(np.float64);an=np.linalg.norm(actual,axis=1)
  assert (norm>0).all() and (zn>0).all() and (an>0).all()
  X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-30)
  mh=T-Z-DH;ma=np.zeros_like(T);dh=np.zeros_like(T);da=np.zeros_like(T);eligible=np.zeros(len(rows),dtype=bool);support=[]
  for i,r in enumerate(rows):
   d=0 if r["direction"]=="zh-my" else 1
   rawid=r["z"][l,"ids"];assert np.equal(rawid,rawid.astype(int)).all() and ((rawid>=0)&(rawid<64)).all()
   ids=keep[rawid.astype(int)];w=r["z"][l,"w"].astype(np.float64);v=r["z"][l,"weighted"].reshape(8,2048).astype(np.float64)
   assert len(set(ids))==8 and (w>0).all() and abs(w.sum()-2.826)<1e-4
   assert np.linalg.norm(v.sum(0)-actual[i])/an[i]<.001
   teacher={int(e):float(w) for e,w in zip(ti[i],tw[i])};assert set(teacher)&bykeep<=set(si[i].tolist())
   eligible[i]=set(teacher)&bykeep<=set(ids.tolist())
   if eligible[i]:
    for j,e in enumerate(ids):ma[i]+=v[j]*(teacher.get(int(e),0.)/w[j]-1.)
   miss=0;hit=0
   for e,w0 in teacher.items():
    if e in bykeep:continue
    miss+=1
    if (d,e) not in models:continue
    hit+=1;a,b=models[d,e];q=X[i]@a@b.T
    dh[i]+=w0*zn[i]*q
    if eligible[i]:da[i]+=w0*an[i]*q
   support.append((miss,hit))
  # Fit-only scalar calibration: compare frozen prior gate with two fitted coefficients,
  # M and D kept separate. No test rows used. Clipped least-squares coordinate descent.
  target=T-actual;corr=ma+da;gfit={}
  for d in ("zh-my","my-zh"):
   ix=np.array([i for i in fit if rows[i]["direction"]==d and eligible[i]])
   assert len(ix)>0
   a=ma[ix]/an[ix,None];b=da[ix]/an[ix,None];y=target[ix]/an[ix,None]
   # Regularize to current frozen gate; choose one fixed ridge ratio, no sweep.
   prior=float(gates[0 if d=="zh-my" else 1]);u=v=prior
   aa=float(np.sum(a*a));bb=float(np.sum(b*b));ab=float(np.sum(a*b));ay=float(np.sum(a*y));by=float(np.sum(b*y))
   ridge=.1*max(aa,bb,1e-30)
   for _ in range(32):
    u=float(np.clip((ay-ab*v+ridge*prior)/(aa+ridge),0,1));v=float(np.clip((by-ab*u+ridge*prior)/(bb+ridge),0,1))
   gfit[d]=(u,v)
  for i in test:
   r=rows[i];d=r["direction"];gate=float(gates[0 if d=="zh-my" else 1]);u,v=gfit[d]
   def rel(z):return float(np.linalg.norm(z)/norm[i])
   err={"hf_zero":rel(T[i]-Z[i]),"hf_prior_joint":rel(T[i]-Z[i]-gate*(mh[i]+dh[i])),"actual_zero":rel(target[i]),"actual_reroute_prior":rel(target[i]-float(gates[4 if d=="zh-my" else 5])*ma[i]),"actual_joint_prior":rel(target[i]-gate*corr[i]),"actual_calibrated":rel(target[i]-u*ma[i]-v*da[i]),"hf_actual_retained_gap":rel(Z[i]-actual[i])}
   details.append(dict(id=r["id"],group=r["group"],direction=d,step=r["step"],layer=l,eligible=bool(eligible[i]),missing_calls=support[i][0],supported_calls=support[i][1],errors=err))
  for d in ("zh-my","my-zh"):
   a=[r for r in details if r["layer"]==l and r["direction"]==d];ks=list(a[0]["errors"]);groups=sorted({r["group"] for r in a});rng=np.random.default_rng(127);ix=rng.integers(0,len(groups),(10000,len(groups)));delta={}
   for k in ("actual_reroute_prior","actual_joint_prior","actual_calibrated"):
    q=np.array([np.mean([r["errors"][k]-r["errors"]["actual_zero"] for r in a if r["group"]==g]) for g in groups]);delta[k]={"mean":float(q.mean()),"ci95":np.quantile(q[ix].mean(1),[.025,.975]).tolist()}
   q=np.array([np.mean([r["errors"]["actual_calibrated"]-r["errors"]["actual_joint_prior"] for r in a if r["group"]==g]) for g in groups]);delta["calibrated_vs_prior"]={"mean":float(q.mean()),"ci95":np.quantile(q[ix].mean(1),[.025,.975]).tolist()}
   phase={}
   for ph,v in (("early_decode", [r for r in a if r["step"]<=4]),("later_decode",[r for r in a if r["step"]>4])):
    phase[ph]={"positions":len(v),"mean":{k:float(np.mean([r["errors"][k] for r in v])) for k in ks}} if v else {"positions":0}
   summary[f"{l}/{d}"]={"positions":len(a),"groups":len(groups),"eligible":sum(r["eligible"] for r in a),"missing_calls":sum(r["missing_calls"] for r in a),"supported_calls":sum(r["supported_calls"] for r in a),"gates":gfit[d],"mean":{k:float(np.mean([r["errors"][k] for r in a])) for k in ks},"phase":phase,"paired_group_delta":delta}
  print("LAYER",l,json.dumps({k:v for k,v in summary.items() if k.startswith(str(l)+"/")}),flush=True)
 print("RESULT",save(OUT/"result.json",{"status":"ACTUAL_ON_POLICY_SAME_HIDDEN_RESTORATION_DIAGNOSTIC","rollout_result_sha256":sha(O/"result.json"),"sidecar_manifest_sha256":sha(S/"manifest.json"),"tensor_hashes":used,"fit_positions":len(fit),"holdout_positions":len(test),"summary":summary,"rows":details,"limits":"Original HF FP32 same-hidden target, actual GGUF retained weighted outputs. Frozen sidecar vs two fit-only regularized coefficients (M,D). No teacher forward, no model mutation, no free-generation quality claim. Heldout development source groups, not independent qualification. Local quantization gap is explicit; original model output not actual runtime oracle. Early/later bins descriptive, not fitted."}),flush=True)
