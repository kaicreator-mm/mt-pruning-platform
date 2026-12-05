"""R32 T04: same-hidden local fixed-top8 reweight oracle (CPU).
Two layers, eight calibration sequences, two positions each. No trained router.
"""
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
layers=(9,18);rows=[];selected=[]
for d in ("zh-my","my-zh"):
    rr=[(i,r) for i,r in enumerate(plan["rows"]) if r["direction"]==d]
    rr.sort(key=lambda q:hashlib.sha256(("r32-local-127:"+q[1]["id"]).encode()).hexdigest())
    selected.extend(rr[:4])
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
        if wanted:assert len(z)==8;take.append(dict(id=r["id"],direction=r["direction"],position=pos-1,phase="first_response" if pos==s else "decode4",tensors=z))
    assert o==len(raw) and pos==s+8 and len(take)==2
    rows.extend(take)
assert len(rows)==16
# Euclidean projection onto sum=2.826 and nonnegative.
def simplex(v,total=2.826):
    u=np.sort(v)[::-1];css=np.cumsum(u)-total
    j=np.nonzero(u-css/(np.arange(len(u))+1)>0)[0][-1]
    return np.maximum(v-css[j]/(j+1),0.)
def oracle(E,y,w):
    A=E.astype(np.float64).T;target=y.astype(np.float64);G=A.T@A;b=A.T@target
    L=float(np.linalg.eigvalsh(G)[-1]);assert L>0
    x=w.astype(np.float64);x=simplex(x)
    base=np.linalg.norm(A@x-target)
    for _ in range(300):x=simplex(x-(G@x-b)/L)
    assert abs(x.sum()-2.826)<1e-8 and (x>=0).all()
    opt=np.linalg.norm(A@x-target);assert opt<=base+1e-8*max(1.,base)
    return x,base,opt
# Target-informed support search, not a deployable router. Preserve fixed-top8 solution
# as a candidate, then greedily construct another support and choose the better fit.
def choose_support(E,y,ids,initial_ids,initial_w):
    A=E.astype(np.float64);target=y.astype(np.float64)
    # A rows are retained expert outputs; total weight = 2.826.
    first=int(np.argmin(np.linalg.norm(A*2.826-target,axis=1)))
    S=[first];w=np.array([2.826]);current=A[first]*2.826
    for _ in range(7):
        diff=A*2.826-current
        den=np.einsum("ij,ij->i",diff,diff)
        alpha=np.clip((diff@(target-current))/np.maximum(den,1e-30),0.,1.)
        err=np.linalg.norm(current+alpha[:,None]*diff-target,axis=1)
        err[S]=np.inf;j=int(np.argmin(err));a=float(alpha[j])
        S.append(j);w=np.r_[w*(1-a),2.826*a]
        w,_,_=oracle(A[S],target,w);current=w@A[S]
    q,_,score=oracle(A[S],target,w)
    idx={e:j for j,e in enumerate(ids)}
    fixed=[idx[e] for e in initial_ids]
    f,_,fscore=oracle(A[fixed],target,initial_w)
    if fscore<=score:S,q,score=fixed,f,fscore
    # One bounded swap pass using residual alignment shortlist, refit every candidate.
    residual=target-q@A[S]
    corr=A@residual;corr[S]=-np.inf
    shortlist=np.argsort(-corr,kind="stable")[:4]
    best=(score,S,q)
    for e in shortlist:
        for k in range(8):
            Q=list(S);Q[k]=int(e)
            z,_,v=oracle(A[Q],target,q)
            if v<best[0]:best=(v,Q,z)
    score,S,q=best
    assert len(S)==len(set(S))==8 and score<=fscore+1e-8*max(1.,fscore)
    return [ids[i] for i in S],q,score

torch.set_num_threads(2);torch.set_num_interop_threads(1)
idx=read(H/"model.safetensors.index.json")["weight_map"];out=[];used={}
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
        want=sorted(set(ti.flatten().tolist()+keep.tolist()));E={}
        for e in want:
            ix=torch.arange(len(rows)) if e in mask[str(l)] else torch.where((ti==e).any(1))[0];xx=x[ix];prefix=base+f".experts.{e}"
            gate=get(prefix+".gate_proj.weight");up=get(prefix+".up_proj.weight");down=get(prefix+".down_proj.weight")
            z=F.linear(F.silu(F.linear(xx,gate))*F.linear(xx,up),down)
            for j,k in enumerate(ix.tolist()):E[k,e]=z[j].numpy().copy()
            del gate,up,down,z
        for i,r in enumerate(rows):
            t_ids=ti[i].tolist();s_ids=si[i].tolist();A=np.stack([E[i,e] for e in t_ids]);B=np.stack([E[i,e] for e in s_ids])
            y=tw[i].numpy()@A;w=sw[i].numpy();q,err,fit=oracle(B,y,w)
            scale=max(1e-30,float(np.linalg.norm(y)));obs=r["tensors"][f"ffn_moe_out-{l}"]
            pool=mask[str(l)];Pmat=np.stack([E[i,e] for e in pool]);chosen,cw,cerr=choose_support(Pmat,y,pool,s_ids,w)
            assert set(chosen)<=set(pool) and cerr<=fit+1e-7*max(1.,fit)
            out.append(dict(id=r["id"],direction=r["direction"],phase=r["phase"],position=r["position"],layer=l,teacher_ids=t_ids,student_ids=s_ids,teacher_route_agreement_observed=len(set(t_ids)&set(r["tensors"][f"ffn_moe_topk-{l}"].astype(int))),deleted_mass=float(sum(v for e,v in zip(t_ids,tw[i].tolist()) if e not in mask[str(l)])/2.826),baseline_rel=err/scale,oracle_rel=fit/scale,selection_rel=cerr/scale,selection_ids=chosen,selection_weights=cw.tolist(),selection_changes=8-len(set(chosen)&set(s_ids)),observed_q4_vs_hf_local_rel=float(np.linalg.norm(obs-y)/scale),baseline_weights=w.tolist(),oracle_weights=q.tolist()))
        print("LOCAL_LAYER",l,"positions",len(rows),"experts_evaluated",len(want),flush=True)
result={"status":"SAME_HIDDEN_HF_RETAINED64_SUPPORT_ORACLE_NOT_ROUTER_TRAINING","capture_sha256":sha(D/"capture-complete.json"),"layers":list(layers),"positions":len(rows),"source_tensor_sha256":used,"rows":out,"groups":{},"limitations":"Original HF float32 local computation on GGUF observed teacher ffn_norm; compare teacher and restricted expert outputs using identical input and weights; not exact GGUF math. Oracle greedily searches all retained64 for eight experts then one bounded swap pass, nonnegative weights sum2.826; target known, optimistic attainable local reconstruction, not global optimum or deployable policy. Small calibration only."}
for l in layers:
    for d in ("zh-my","my-zh"):
        for ph in ("first_response","decode4"):
            a=[r for r in out if r["layer"]==l and r["direction"]==d and r["phase"]==ph]
            result["groups"][f"{l}/{d}/{ph}"]={k:float(np.mean([r[k] for r in a])) for k in ("baseline_rel","oracle_rel","selection_rel","selection_changes","deleted_mass","observed_q4_vs_hf_local_rel","teacher_route_agreement_observed")}
f=D/"local-selection-oracle-v1.json"
with f.open("x") as h:json.dump(result,h,indent=2,allow_nan=False)
print("SELECTION_ORACLE",sha(f),json.dumps(result["groups"]),flush=True)
