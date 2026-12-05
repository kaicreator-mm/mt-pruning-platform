"""R32: fixed rank8 residual generalization on disjoint calibration samples."""
import pathlib as P,json,hashlib,struct,sys,collections as C
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from contextlib import ExitStack
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";H=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def check(p,h):assert sha(p)==h,str(p)
check(D/"capture-complete.json","cfbea8eca945406a89a835d31c5288e9ca90d79f48eed1242fd0d712a71cf74d")
check(D/"wave-analysis.json","0ae18359e885159f906a7e6ecb001a3b1835809634ac21fab0f428c1a0e105d3")
check(H/"config.json","1212e1c3d7e015085d58b14060130e966e94f143218ffcaedf660d8769b51aae")
check(H/"model.safetensors.index.json","b3313713c3788dc4d52f515ea8de5e63e5b05d3001883c152e4e3a18fe3b70c4")
maskp=R/"r28-mask-design/out/mask-robust64.json";check(maskp,"b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3")
mask=read(maskp);mask=mask.get("kept",mask)
plan=read(D/"plan.json");cap=read(D/"capture-complete.json");assert cap["plan_sha256"]==sha(D/"plan.json")
layers=(9,);rows=[];selected=[];split={}
for d in ("zh-my","my-zh"):
    rr=[(i,r) for i,r in enumerate(plan["rows"]) if r["direction"]==d]
    rr.sort(key=lambda q:hashlib.sha256(("r32-local-127:"+q[1]["id"]).encode()).hexdigest())
    assert len(rr)==23
    selected.extend(rr)
    for k,(_,r) in enumerate(rr):split[r['id']]='fit' if k<12 else 'holdout'
for i,r in selected:
    name=f"teacher/{i}-1.bin";p=D/name;check(p,cap["files"][name]["sha256"]);raw=p.read_bytes();s=len(r["prompt_ids"])
    assert struct.unpack_from("<6i",raw)==(0x52333231,120832,s,s+8,128,1)
    o=24;pos=0;take=[]
    while True:
        start=struct.unpack_from("<i",raw,o)[0];o+=4
        if start==-1:break
        n,nt=struct.unpack_from("<2i",raw,o);o+=8;assert start==pos and nt==378 and n==(min(32,s-pos) if pos<s else 1);o+=120832*4
        pos+=n;wanted=pos in (s,s+4);z={}
        for _ in range(nt):
            ln=struct.unpack_from("<i",raw,o)[0];o+=4;tag=raw[o:o+ln].decode("ascii");o+=ln;k=struct.unpack_from("<i",raw,o)[0];o+=4
            if wanted and tag in {f"{a}-{l}" for l in layers for a in ("ffn_norm","ffn_moe_out","ffn_moe_topk","ffn_moe_weights_scaled")}:z[tag]=np.frombuffer(raw,dtype="<f4",count=k,offset=o).copy()
            o+=4*k
        if wanted:assert len(z)==4;take.append(dict(id=r["id"],direction=r["direction"],position=pos-1,phase="first_response" if pos==s else "decode4",tensors=z))
    assert o==len(raw) and pos==s+8 and len(take)==2
    rows.extend(take)
assert len(rows)==92
torch.set_num_threads(2);torch.set_num_interop_threads(1)
idx=read(H/"model.safetensors.index.json")["weight_map"];out=[];used={};residuals=[];features=[]
with ExitStack() as st,torch.inference_mode():
    handles={}
    def get(key):
        n=idx[key]
        if n not in handles:handles[n]=st.enter_context(safe_open(str(H/n),framework="pt",device="cpu"))
        t=handles[n].get_tensor(key)
        used[key]=hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        return t.float()
    for l in layers:
        base=f"model.layers.{l}.mlp";x=torch.from_numpy(np.stack([r["tensors"][f"ffn_norm-{l}"] for r in rows]))
        router=get(base+".router.gate.weight");bias=get(base+".expert_bias")
        p=F.linear(x,router).sigmoid();sel=p+bias
        keep=torch.tensor(mask[str(l)],dtype=torch.long)
        assert router.shape==(128,2048) and len(keep)==64
        ti=sel.topk(8,dim=1).indices;si=keep[sel[:,keep].topk(8,dim=1).indices]
        tw=p.gather(1,ti);tw=tw/tw.sum(1,keepdim=True)*2.826
        sw=p.gather(1,si);sw=sw/sw.sum(1,keepdim=True)*2.826
        want=sorted(set(ti.flatten().tolist()+si.flatten().tolist()));E={}
        for e in want:
            ix=torch.where(((ti==e)|(si==e)).any(1))[0];xx=x[ix];prefix=base+f".experts.{e}"
            gate=get(prefix+".gate_proj.weight");up=get(prefix+".up_proj.weight");down=get(prefix+".down_proj.weight")
            z=F.linear(F.silu(F.linear(xx,gate))*F.linear(xx,up),down)
            for j,k in enumerate(ix.tolist()):E[k,e]=z[j].numpy().copy()
            del gate,up,down,z
        for i,r in enumerate(rows):
            t_ids=ti[i].tolist();s_ids=si[i].tolist();A=np.stack([E[i,e] for e in t_ids]);B=np.stack([E[i,e] for e in s_ids])
            y=tw[i].numpy()@A;w=sw[i].numpy();res=y-w@B;err=float(np.linalg.norm(res));residuals.append(res);features.append(x[i].numpy().copy())
            scale=max(1e-30,float(np.linalg.norm(y)));obs=r["tensors"][f"ffn_moe_out-{l}"]
            out.append(dict(id=r["id"],direction=r["direction"],phase=r["phase"],position=r["position"],layer=l,teacher_ids=t_ids,student_ids=s_ids,teacher_route_agreement_observed=len(set(t_ids)&set(r["tensors"][f"ffn_moe_topk-{l}"].astype(int))),deleted_mass=float(sum(v for e,v in zip(t_ids,tw[i].tolist()) if e not in mask[str(l)])/2.826),baseline_rel=err/scale,observed_q4_vs_hf_local_rel=float(np.linalg.norm(obs-y)/scale),baseline_weights=w.tolist()))
        print("LOCAL_LAYER",l,"positions",len(rows),"experts_evaluated",len(want),flush=True)

# Independent held-out article/sample IDs. Fit from teacher-side features only.
# Relative error objective, fixed ridge regularization, rank8 output basis.
X=np.stack(features).astype(np.float64);Y=np.stack(residuals).astype(np.float64)
assert X.shape==Y.shape==(92,2048)
norms=np.array([np.linalg.norm(y)/max(z["baseline_rel"],1e-30) for y,z in zip(Y,out)])
# Handle exactly zero residual separately by reconstructing target scale from
# the captured teacher routed output (only needed for zero-residual rows).
for i,z in enumerate(out):
    if norms[i]<1e-20:norms[i]=np.linalg.norm(rows[i]["tensors"]["ffn_moe_out-9"])
assert (norms>0).all()
fit=np.array([i for i,z in enumerate(out) if split[z["id"]]=="fit"])
hold=np.array([i for i,z in enumerate(out) if split[z["id"]]=="holdout"])
assert len(fit)==48 and len(hold)==44
# Row-normalized objective, no holdout fitting or hyperparameter search.
# Scale feature vectors by fixed fit RMS only, weight targets by teacher norm.
scale=float(np.sqrt(np.mean(X[fit]**2)));X=X/scale/np.sqrt(X.shape[1])
A=X[fit]/norms[fit,None];B=Y[fit]/norms[fit,None]
# top-8 singular vectors of normalized residuals, fitted only on fit rows
_,sv,V=np.linalg.svd(B,full_matrices=False);V=V[:8].T
gram=A@A.T;reg=.1*float(np.trace(gram)/len(fit))
assert reg>0
coef=A.T@np.linalg.solve(gram+reg*np.eye(len(fit)),B@V)
pred=(X@coef)@V.T
# simple constant residual comparator, weighted by teacher output scale
mean=(Y[fit]/norms[fit,None]**2).sum(0)/np.sum(1/norms[fit]**2)
for i,z in enumerate(out):
    z.update(split=split[z["id"]],constant_rel=float(np.linalg.norm(Y[i]-mean)/norms[i]),rank8_rel=float(np.linalg.norm(Y[i]-pred[i])/norms[i]))
    assert abs(np.linalg.norm(Y[i])/norms[i]-z["baseline_rel"])<1e-6
groups={}
for sp in ("fit","holdout"):
    for d in ("zh-my","my-zh"):
        for ph in ("first_response","decode4"):
            a=[z for z in out if z["split"]==sp and z["direction"]==d and z["phase"]==ph]
            groups[f"{sp}/{d}/{ph}"]={"n":len(a),**{k:float(np.mean([z[k] for z in a])) for k in ("baseline_rel","constant_rel","rank8_rel","deleted_mass")}}
result={"status":"HELDOUT_LOCAL_RANK8_RESIDUAL_DIAGNOSTIC","capture_sha256":sha(D/"capture-complete.json"),"source_tensor_sha256":used,"rows":out,"groups":groups,"rank":8,"ridge_ratio":.1,"fit_samples":24,"holdout_samples":22,"fit_residual_energy_top8":float(np.sum(sv[:8]**2)/np.sum(sv**2)),"limitations":"Teacher-side hidden state, original HF FP32 same-input local reference; rank8 additive linear residual prediction is not an implemented Shared FFN or model LoRA. 46 historical calibration samples; no translation evaluation or deployment. Fixed fit/holdout split by sample; previous diagnostic layer selection used all calibration data."}
f=D/"local-rank8-residual-v1.json"
with f.open("x") as h:json.dump(result,h,indent=2,allow_nan=False)
print("RESIDUAL",sha(f),json.dumps(groups),"fit_top8_energy",result["fit_residual_energy_top8"],flush=True)
