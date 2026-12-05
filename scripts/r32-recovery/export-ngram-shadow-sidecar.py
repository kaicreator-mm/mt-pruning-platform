"""R32 M2b: held-out residual predictability from retained-route/hidden/short history.
Reuses original source-group split; target-informed projection is an oracle only.
"""
import pathlib as P,json,hashlib,struct,sys,collections as C
import numpy as np
import struct
import torch
import torch.nn.functional as F
from safetensors import safe_open
from contextlib import ExitStack
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";H=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06";O=D/"ngram-fusion-structure-v1";OUT=D/"ngram-shadow-sidecar-v1"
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
  router=get(prefix+".router.gate.weight");bias=get(prefix+".expert_bias");p=F.linear(x,router).sigmoid();sel=p+bias;keep=torch.tensor(mask[str(l)],dtype=torch.long)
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
  old=rd(D/"ngram-shadow-route-v1/result.json","1c579a1913cf60afa53a4beee3455626aa3945df176e3d2056ed55ea370a106b")
  records=[];pred=np.zeros((len(test),2048));pos={int(i):j for j,i in enumerate(test)};trset=set(fit.tolist())
  for e,(ix,vec,weight) in missing.items():
   for di,d in enumerate(("zh-my","my-zh")):
    tr=[j for j,i in enumerate(ix) if i in trset and rows[i]["direction"]==d]
    if len(tr)<6 or len({rows[ix[j]]["group"] for j in tr})<4:continue
    a=ix[tr];B=vec[tr]/zs[a,None];_,_,V=np.linalg.svd(B,full_matrices=False);V=V[:16].T
    G=Hx[a]@Hx[a].T;reg=.1*np.trace(G)/len(a)
    W=Hx[a].T@np.linalg.solve(G+reg*np.eye(len(a)),B@V)
    W=W.astype("<f4");V=V.astype("<f4")
    assert W.shape==V.shape and W.shape[0]==2048
    records.append((di,e,W,V))
    for j,g in enumerate(ix):
     if int(g) in pos and rows[g]["direction"]==d:
      pred[pos[int(g)]]+=(Hx[g]@W.astype(np.float64))@V.astype(np.float64).T*weight[j]*zs[g]
  gates=[old["summary"][f"{l}/{d}"]["gates"]["hidden_joint"] for d in ("zh-my","my-zh")]
  gateD=[old["summary"][f"{l}/{d}"]["gates"]["hidden_deleted"] for d in ("zh-my","my-zh")]
  gateM=[old["summary"][f"{l}/{d}"]["gates"]["reroute"] for d in ("zh-my","my-zh")]
  expected={(r["id"],r["step"]):r["errors"] for r in old["rows"] if r["layer"]==l}
  maxerr=0.
  for j,i in enumerate(test):
   di=0 if rows[i]["direction"]=="zh-my" else 1
   e=expected[rows[i]["id"],rows[i]["step"]]
   for k,v,g in (("hidden_joint_gated",Mix[i]+pred[j],gates[di]),("hidden_deleted_gated",pred[j],gateD[di])):
    maxerr=max(maxerr,abs(np.linalg.norm(Y[i]-g*v)/norm[i]-e[k]))
  assert maxerr<1e-5,maxerr
  dest=OUT/f"layer-{l}.bin"
  with dest.open("xb") as f:
   f.write(struct.pack("<5I",0x52335343,1,l,2048,len(records)))
   f.write(np.asarray(keep.tolist(),dtype="<i4").tobytes())
   f.write(router.numpy().astype("<f4").tobytes());f.write(bias.numpy().astype("<f4").tobytes())
   f.write(np.asarray(gates+gateD+gateM,dtype="<f4").tobytes())
   for di,e,W,V in records:
    f.write(struct.pack("<3I",di,e,W.shape[1]));f.write(W.tobytes());f.write(V.tobytes())
  summary[str(l)]={"sha256":sha(dest),"bytes":dest.stat().st_size,"records":len(records),"max_heldout_error_difference_vs_dual":maxerr,"gates_joint":gates,"gates_deleted":gateD,"gates_reroute":gateM}
  print("EXPORTED",l,json.dumps(summary[str(l)]),flush=True)
 print("RESULT",save(OUT/"manifest.json",{"status":"ACTUAL_FIT_ONLY_EXPERT_SURROGATE_SIDECAR","parent_result_sha256":sha(D/"ngram-shadow-route-v1/result.json"),"capture_sha256":sha(O/"capture-complete.json"),"model_sha256":plan["model_sha256"],"layers":summary,"bytes":sum(v["bytes"] for v in summary.values()),"format":"little endian magic 0x52335343/version1/layer/hidden/record count; keep64 i32, router128x2048 and bias128 f32, joint/delete/reroute gates each2 f32 (zh-my,my-zh), records direction/expert/rank u32 then W,V each hidden x rank row-major f32","limits":"Only train group labels used to fit and calibrate; compare exported primal float32 prediction to prior dual heldout local result for export fidelity, not independent quality. Same HF local reference. Sidecar not inserted in runtime yet."}),json.dumps(summary),flush=True)
