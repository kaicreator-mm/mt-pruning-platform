"""R32: student-hidden bridge and phase-specific rank8 compensation diagnostic."""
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
def extract(i,r,model,width):
    name=f"{model}/{i}-1.bin";p=D/name;check(p,cap["files"][name]["sha256"]);raw=p.read_bytes();s=len(r["prompt_ids"])
    assert struct.unpack_from("<6i",raw)==(0x52333231,120832,s,s+8,width,1)
    o=24;pos=0;take=[]
    while True:
        start=struct.unpack_from("<i",raw,o)[0];o+=4
        if start==-1:break
        n,nt=struct.unpack_from("<2i",raw,o);o+=8;assert start==pos and nt==378 and n==(min(32,s-pos) if pos<s else 1);o+=120832*4
        pos+=n;wanted=pos in (s,s+4);z={}
        for _ in range(nt):
            ln=struct.unpack_from("<i",raw,o)[0];o+=4;tag=raw[o:o+ln].decode("ascii");o+=ln;k=struct.unpack_from("<i",raw,o)[0];o+=4
            if wanted and tag in {f"{a}-9" for a in ("ffn_norm","ffn_moe_out","ffn_moe_topk","ffn_moe_weights_scaled")}:z[tag]=np.frombuffer(raw,dtype="<f4",count=k,offset=o).copy()
            o+=4*k
        if wanted:assert len(z)==4;take.append((pos-1,z))
    assert o==len(raw) and pos==s+8 and len(take)==2
    return take
for i,r in selected:
    t=extract(i,r,"teacher",128);s=extract(i,r,"student",64)
    for j,((p,a),(q,b)) in enumerate(zip(t,s)):
        assert p==q
        rows.append(dict(id=r["id"],direction=r["direction"],position=p,phase="first_response" if j==0 else "decode4",teacher=a,student=b))
assert len(rows)==92
torch.set_num_threads(2);torch.set_num_interop_threads(1)
idx=read(H/"model.safetensors.index.json")["weight_map"];used={}
with ExitStack() as st,torch.inference_mode():
    handles={}
    def get(key):
        n=idx[key]
        if n not in handles:handles[n]=st.enter_context(safe_open(str(H/n),framework="pt",device="cpu"))
        t=handles[n].get_tensor(key)
        used[key]=hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        return t.float()
    base="model.layers.9.mlp";X={m:torch.from_numpy(np.stack([r[m]["ffn_norm-9"] for r in rows])) for m in ("teacher","student")}
    x=torch.cat([X["teacher"],X["student"]],0);n=len(rows)
    router=get(base+".router.gate.weight");bias=get(base+".expert_bias")
    p=F.linear(x,router).sigmoid();sel=p+bias;keep=torch.tensor(mask["9"],dtype=torch.long)
    assert router.shape==(128,2048) and len(keep)==64
    ti=sel.topk(8,dim=1).indices;si=keep[sel[:,keep].topk(8,dim=1).indices]
    tw=p.gather(1,ti);tw=tw/tw.sum(1,keepdim=True)*2.826
    sw=p.gather(1,si);sw=sw/sw.sum(1,keepdim=True)*2.826
    E={}
    for e in sorted(set(ti.flatten().tolist()+si.flatten().tolist())):
        ix=torch.where(((ti==e)|(si==e)).any(1))[0];xx=x[ix];prefix=base+f".experts.{e}"
        gate=get(prefix+".gate_proj.weight");up=get(prefix+".up_proj.weight");down=get(prefix+".down_proj.weight")
        z=F.linear(F.silu(F.linear(xx,gate))*F.linear(xx,up),down)
        for j,k in enumerate(ix.tolist()):E[k,e]=z[j].numpy().copy()
        del gate,up,down,z
    target=[];pruned=[]
    for i in range(2*n):
        target.append(tw[i].numpy()@np.stack([E[i,e] for e in ti[i].tolist()]))
        pruned.append(sw[i].numpy()@np.stack([E[i,e] for e in si[i].tolist()]))
    # Test the actual shared FFN down-projection feature if the existing HF tensor naming supports it.
    sh=[k for k in idx if k.startswith(base+".") and "shared" in k and k.endswith("gate_proj.weight")]
    assert len(sh)==1,sh
    prefix=sh[0][:-len(".gate_proj.weight")]
    h=F.silu(F.linear(X["student"],get(prefix+".gate_proj.weight")))*F.linear(X["student"],get(prefix+".up_proj.weight"))
    down=get(prefix+".down_proj.weight");assert down.shape==(2048,h.shape[1])
    feat=h.numpy().astype(np.float64)
Yt=np.stack(target[:n]).astype(np.float64);Ys=np.stack(target[n:]).astype(np.float64)
Rt=Yt-np.stack(pruned[:n]);Rs=Ys-np.stack(pruned[n:])
Xt=X["teacher"].numpy().astype(np.float64);Xs=X["student"].numpy().astype(np.float64)
Ot=np.stack([r["teacher"]["ffn_moe_out-9"] for r in rows]).astype(np.float64)
Os=np.stack([r["student"]["ffn_moe_out-9"] for r in rows]).astype(np.float64)
# First isolate same-hidden local functional loss on the student input. Separately
# bridge actual observed teacher/student routed outputs, which includes upstream and quantization.
Ycross=Ot-Os
nt=np.linalg.norm(Yt,axis=1);ns=np.linalg.norm(Ys,axis=1);nc=np.linalg.norm(Ot,axis=1)
assert (nt>0).all() and (ns>0).all() and (nc>0).all()
def fit_predict(Xfit,Y,N,ids,Xpredict):
    scale=float(np.sqrt(np.mean(Xfit[ids]**2)));assert scale>0
    Xfit=Xfit/scale/np.sqrt(Xfit.shape[1]);Xp=Xpredict/scale/np.sqrt(Xfit.shape[1])
    A=Xfit[ids]/N[ids,None];B=Y[ids]/N[ids,None]
    _,sv,V=np.linalg.svd(B,full_matrices=False);V=V[:8].T
    gram=A@A.T;reg=.1*float(np.trace(gram)/len(ids));assert reg>0
    coef=A.T@np.linalg.solve(gram+reg*np.eye(len(ids)),B@V)
    return (Xp@coef)@V.T
out=[];stats={}
for ph in ("first_response","decode4"):
    fit=np.array([i for i,r in enumerate(rows) if r["phase"]==ph and split[r["id"]]=="fit"])
    hold=np.array([i for i,r in enumerate(rows) if r["phase"]==ph and split[r["id"]]=="holdout"])
    assert len(fit)==24 and len(hold)==22
    trans=fit_predict(Xt,Rt,nt,fit,Xs)
    direct=fit_predict(Xs,Rs,ns,fit,Xs)
    shared=fit_predict(feat,Rs,ns,fit,feat)
    cross=fit_predict(feat,Ycross,nc,fit,feat)
    mean=(Rs[fit]/ns[fit,None]**2).sum(0)/np.sum(1/ns[fit]**2)
    for i in np.r_[fit,hold]:
        r=rows[i];z={k:r[k] for k in ("id","direction","phase","position")}
        z.update(split=split[r["id"]],local_base=float(np.linalg.norm(Rs[i])/ns[i]),local_constant=float(np.linalg.norm(Rs[i]-mean)/ns[i]),teacher_transfer=float(np.linalg.norm(Rs[i]-trans[i])/ns[i]),student_rank8=float(np.linalg.norm(Rs[i]-direct[i])/ns[i]),shared_rank8=float(np.linalg.norm(Rs[i]-shared[i])/ns[i]),cross_base=float(np.linalg.norm(Ycross[i])/nc[i]),cross_shared_rank8=float(np.linalg.norm(Ycross[i]-cross[i])/nc[i]),teacher_route_overlap=len(set(ti[i].tolist())&set(r["teacher"]["ffn_moe_topk-9"].astype(int))),student_route_overlap=len(set(si[i+n].tolist())&set(keep[r["student"]["ffn_moe_topk-9"].astype(int)].tolist())))
        out.append(z)
for sp in ("fit","holdout"):
    for d in ("zh-my","my-zh"):
        for ph in ("first_response","decode4"):
            a=[z for z in out if z["split"]==sp and z["direction"]==d and z["phase"]==ph]
            stats[f"{sp}/{d}/{ph}"]={"n":len(a),**{k:float(np.mean([z[k] for z in a])) for k in ("local_base","local_constant","teacher_transfer","student_rank8","shared_rank8","cross_base","cross_shared_rank8","teacher_route_overlap","student_route_overlap")}}
result={"status":"STUDENT_STATE_PHASE_SPECIFIC_LOCAL_COMPENSATION_DIAGNOSTIC","capture_sha256":sha(D/"capture-complete.json"),"source_tensor_sha256":used,"rank":8,"ridge_ratio":.1,"fit_samples":24,"holdout_samples":22,"shared_feature_width":int(feat.shape[1]),"groups":stats,"rows":out,"limitations":"Phase-specific fit-disjoint historical calibration only. Same-input original HF FP32 reference on actual captured student/teacher normalized hidden state; cross-state target includes upstream and quantization. Shared features computed from HF weights on observed student state; hypothetical low-rank down-projection delta, not deployed or trained on live rollout. Phase-gated correction requires runtime support; no claim of independent translation quality."}
f=D/"student-state-bridge-v1.json"
with f.open("x") as h:json.dump(result,h,indent=2,allow_nan=False)
print("BRIDGE",sha(f),json.dumps(stats),flush=True)
