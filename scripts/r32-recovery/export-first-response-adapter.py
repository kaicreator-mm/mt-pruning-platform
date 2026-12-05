"""R32: export one first-response-only Shared FFN adapter, diagnostic candidate."""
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
# Reconstruct the already evaluated first-response local fit, with factors.
fit=np.array([i for i,r in enumerate(rows) if r["phase"]=="first_response" and split[r["id"]]=="fit"])
hold=np.array([i for i,r in enumerate(rows) if r["phase"]=="first_response" and split[r["id"]]=="holdout"])
assert len(fit)==24 and len(hold)==22
scale=float(np.sqrt(np.mean(feat[fit]**2)))*np.sqrt(feat.shape[1])
X=feat/scale;A=X[fit]/ns[fit,None];B=Rs[fit]/ns[fit,None]
_,sv,V=np.linalg.svd(B,full_matrices=False);V=V[:8].T
gram=A@A.T;reg=.1*float(np.trace(gram)/len(fit))
coef=A.T@np.linalg.solve(gram+reg*np.eye(len(fit)),B@V)
a=np.ascontiguousarray((coef.T/scale).astype(np.float32));b=np.ascontiguousarray(V.astype(np.float32))
assert a.shape==(8,768) and b.shape==(2048,8)
pred=(feat@a.T)@b.T
previous=read(D/"student-state-bridge-v1.json")
check(D/"student-state-bridge-v1.json","4533cd2acc67f000855fd95aa545d1190c5955c9b6a4d438dfbc3c4c018c619d")
prior={(r["id"],r["phase"]):r for r in previous["rows"]}
err=[float(np.linalg.norm(Rs[i]-pred[i])/ns[i]) for i in range(len(rows))]
assert max(abs(err[i]-prior[(rows[i]["id"],rows[i]["phase"])]["shared_rank8"]) for i in np.r_[fit,hold])<1e-6
# Native adapter metadata and matrix orientation; no base model modifications.
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"))
import gguf
O=D/"first-response-adapter-v1";O.mkdir(mode=0o700)
f=O/"layer9-first-response.gguf"
w=gguf.GGUFWriter(str(f),"hy_v3")
w.add_type("adapter");w.add_name("r32 layer9 first-response local compensation")
w.add_string("adapter.type","lora");w.add_float32("adapter.lora.alpha",8.)
w.add_tensor("blk.9.ffn_down_shexp.weight.lora_a",a)
w.add_tensor("blk.9.ffn_down_shexp.weight.lora_b",b)
w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()
q=gguf.GGUFReader(str(f));assert len(q.tensors)==2
for t in q.tensors:
    expect=a if t.name.endswith("lora_a") else b
    assert tuple(t.data.shape)==expect.shape and np.array_equal(t.data,expect)
# Four held-out samples, two per direction, for actual native intervention only.
chosen=[]
for d in ("zh-my","my-zh"):
    ii=[int(i) for i in hold if rows[i]["direction"]==d][:2]
    chosen.extend([rows[i]["id"] for i in ii])
assert len(set(chosen))==4
rr=[next(r for r in plan["rows"] if r["id"]==i) for i in chosen]
with (O/"inputs.txt").open("x") as h:
    h.write(str(len(rr))+"\n")
    for r in rr:h.write(f'{len(r["prompt_ids"])} 8\n'+" ".join(map(str,r["prompt_ids"]+r["prefix"]))+"\n")
result={"status":"FIRST_RESPONSE_ADAPTER_EXPORTED_NOT_RUNTIME_QUALIFIED","adapter_sha256":sha(f),"adapter_bytes":f.stat().st_size,"input_sha256":sha(O/"inputs.txt"),"source_bridge_sha256":sha(D/"student-state-bridge-v1.json"),"rank":8,"alpha":8.,"factor_elements":a.size+b.size,"fit_ids":[rows[i]["id"] for i in fit],"probe_rows":rr,"heldout_local_errors":{d:float(np.mean([err[i] for i in hold if rows[i]["direction"]==d])) for d in ("zh-my","my-zh")},"limits":"Only final prompt token; same hidden local original HF target; not a merged all-token adapter. Four historical fit-disjoint calibration prompts, not independent translation qualification. Native activation and KV behavior require test."}
with (O/"plan.json").open("x") as h:json.dump(result,h,indent=2,allow_nan=False)
print("ADAPTER",sha(O/"plan.json"),json.dumps(result,ensure_ascii=False),flush=True)
