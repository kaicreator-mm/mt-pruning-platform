"""R32 actual K64 response KD backward qualification, no optimizer and no checkpoint.
Matched CE vs 0.5 CE + 0.5 KD on identical frozen parameters and real candidate tokens.
"""
import pathlib as P,json,hashlib,sys,math,collections as C,importlib.util,fcntl,time
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";W=D/"teacher-cache-v1"
RUN="r32-kd-backward-v2";BASE=R/"r29-k64-qlora-feas-v1/nf4-feasibility-v3.py"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def check(p,h):assert sha(p)==h,str(p)
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
l=read(P.Path.home()/".cache/v100-shared-lease/lease.json")
assert l["project"]=="mt-pruning-platform" and l["batch"]==l["unit"]==RUN and l["kind"]=="gpu" and "/"+RUN+".service" in P.Path("/proc/self/cgroup").read_text()
for lock in (P.Path.home()/".cache/v100-shared-lease/lease.lock",R/"r23-admissions/pipeline.lock",R/"r23-admissions/batch.lock",P.Path.home()/"audio-kg-full-two-r10/manual-full.lock"):
    with lock.open("rb") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise RuntimeError("required lock not held "+str(lock))
check(BASE,"277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4")
check(R/"r28-mask-design/out/mask-robust64.json","b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3")
check(D/"sparse_kd.py","033ab03112ce44015efe7f92db1d0ee704d3fe293814fe3584601a99b544575c")
check(W/"plan.json","31a730159ee65e1c23a574e704f0c3610b932d6ae868169d8ee36c7a3a0a3123")
check(W/"complete.json","26a706ceb12ed269c082d40cd2e964e75ecd6e2440b7666760fd09f8d4623af5")
check(W/"sparse-targets.json","1bc0cbf29bf79218bac0b2acc2ed813e236cc91d4c4a43d4d0ebd23eb32b1897")
p=read(W/"plan.json");c=read(W/"complete.json");cache=read(W/"sparse-targets.json");assert c["plan_sha256"]==cache["plan_sha256"]==sha(W/"plan.json") and c["targets_sha256"]==sha(W/"sparse-targets.json")
assert cache["temperature"]==1.0 and cache["top_k"]==64 and len(cache["rows"])==len(p["rows"])==32
for n,v in c["raw"].items():
    f=W/"teacher"/n;assert f.stat().st_size==v["bytes"];check(f,v["sha256"])
by={r["id"]:r for r in cache["rows"]};assert len(by)==32
for r in p["rows"]:
    q=by[r["id"]];s=r["response_start"];ids=r["input_ids"];assert q["sequence_sha256"]==hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()
    assert q["split"]==r["split"] and q["direction"]==r["direction"] and q["response_start"]==s
    assert len(q["targets"])==len(ids)-s and ids[-1]==120025
    for i,t in enumerate(q["targets"]):
        assert t["position"]==s+i-1 and t["target_token"]==ids[s+i] and len(t["ids"])==len(set(t["ids"]))==len(t["top_logp"])==64
        assert all(type(j)==int and 0<=j<120832 for j in t["ids"]) and all(math.isfinite(v) and v<=1e-9 for v in t["top_logp"]+[t["tail_logp"]])
        assert abs(sum(math.exp(x) for x in t["top_logp"]+[t["tail_logp"]])-1)<1e-9
assert sum(len(q["targets"]) for q in by.values())==2471
# Longest real train rows in both directions, batch4 and actual response alignment.
batch=[]
for d in ("zh-my","my-zh"):
    batch+=sorted([r for r in p["rows"] if r["split"]=="train" and r["direction"]==d],key=lambda r:(-len(r["input_ids"]),r["id"]))[:2]
assert len(batch)==4 and len({r["article"] for r in batch})==4
counts={d:sum(len(r["input_ids"])-r["response_start"] for r in batch if r["direction"]==d) for d in ("zh-my","my-zh")}
print("QUALIFICATION_BATCH",[(r["id"],r["direction"],len(r["input_ids"])) for r in batch],counts,flush=True)
import torch
import torch.nn.functional as F
assert torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,0) and "sm_70" in torch.cuda.get_arch_list()
torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127)
m=load(BASE,"r32base");kd=load(D/"sparse_kd.py","r32kd");reader=m.Reader()
O=D/"kd-backward-v2";O.mkdir(mode=0o700)
try:
    model=m.Model(reader);iv=m.inventory(model)
    assert iv["routed_quantized_linear"]==9024 and len(reader.used)==9649
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert len(params)==672 and sum(x.numel() for x in params.values())==10076160
    versions={n:p._version for n,p in model.named_parameters()}
    init={n:p.detach().cpu().clone() for n,p in params.items()}
    results=[];grad0=None
    for arm in ("ce","ce_plus_kd"):
        model.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
        N=max(len(r["input_ids"]) for r in batch);t=torch.full((4,N),120025,device="cuda",dtype=torch.long)
        for i,r in enumerate(batch):t[i,:len(r["input_ids"])]=torch.tensor(r["input_ids"],device="cuda")
        z=model(t);loss=0.;terms=[]
        for i,r in enumerate(batch):
            s=r["response_start"];e=len(r["input_ids"]);zz=z[i,s-1:e-1,:]
            ce=F.cross_entropy(zz,t[i,s:e],reduction="sum");n=e-s;assert torch.isfinite(ce).item()
            k=None
            if arm=="ce_plus_kd":
                q=by[r["id"]]["targets"];ids=torch.tensor([x["ids"] for x in q],device="cuda",dtype=torch.long);lp=torch.tensor([x["top_logp"] for x in q],device="cuda",dtype=torch.float32);tail=torch.tensor([x["tail_logp"] for x in q],device="cuda",dtype=torch.float32)
                # Bound per-call complement allocation while preserving full denominator.
                k=sum(kd.coarse_kd(zz[j:j+32],ids[j:j+32],lp[j:j+32],tail[j:j+32]) for j in range(0,n,32))
            loss=loss+.5*(ce if k is None else .5*ce+.5*k)/counts[r["direction"]]
            terms.append(dict(id=r["id"],direction=r["direction"],tokens=n,ce=float(ce.detach())/n,kd=None if k is None else float(k.detach())/n))
        assert torch.isfinite(loss).item()
        value=float(loss.detach());loss.backward();torch.cuda.synchronize()
        gs={n:p.grad.detach().cpu().float().clone() for n,p in params.items() if p.grad is not None}
        assert len(gs)==672 and all(torch.isfinite(x).all().item() for x in gs.values())
        norm=math.sqrt(sum(float(x.double().square().sum()) for x in gs.values()));assert math.isfinite(norm) and norm>0
        assert all(p._version==versions[n] and (p.requires_grad or p.grad is None) for n,p in model.named_parameters())
        assert all(torch.equal(p.detach().cpu(),init[n]) for n,p in params.items())
        result=dict(arm=arm,loss=value,gradient_norm=norm,seconds=time.monotonic()-start,terms=terms,**m.mem(),total_mib=torch.cuda.get_device_properties(0).total_memory/2**20)
        if grad0 is None:grad0=gs
        else:
            dot=sum(float((gs[n].double()*grad0[n].double()).sum()) for n in gs);n0=results[0]["gradient_norm"]
            result["gradient_cosine_vs_ce"]=dot/(norm*n0);result["gradient_relative_change_vs_ce"]=math.sqrt(sum(float((gs[n].double()-grad0[n].double()).square().sum()) for n in gs))/n0
        print("ARM",json.dumps(result,allow_nan=False),flush=True);results.append(result)
        del z,loss,ce,zz,t,gs,k
    receipt=dict(status="PASS_REAL_K64_KD_BACKWARD_NO_OPTIMIZER",cache_sha256=sha(W/"sparse-targets.json"),base_sha256=sha(BASE),source_sha256=sha(P.Path(__file__)),inventory=iv,rows=[r["id"] for r in batch],counts=counts,results=results,limitations="Real 4 historical K128 sequence candidates, no optimizer, no parameter change, no translation quality claim; NF4 training vs GGUF teacher runtime differs; candidate data auto-filtered, not human semantic gold.")
    f=O/"receipt.json"
    with f.open("x") as h:json.dump(receipt,h,indent=2,allow_nan=False)
    print("BACKWARD_COMPLETE",sha(f),flush=True)
finally:reader.close()
