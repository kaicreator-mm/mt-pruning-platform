"""R32 matched CE vs semantic-span weighted CE on identical reviewed recovery sequences."""
import pathlib as P,json,hashlib,sys,math,collections as C,importlib.util,fcntl,time,random,os
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";W=D/"teacher-cache-v1";O=D/"boundary-weighted-pilot-v1"
BASE=R/"r29-k64-qlora-feas-v1/nf4-feasibility-v3.py"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def check(p,h):assert sha(p)==h,str(p)
def dump(p,x):
    with p.open("x") as f:json.dump(x,f,sort_keys=True,allow_nan=False,indent=2)
    return sha(p)
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def run(plan_sha):
    check(O/"plan.json",plan_sha);p=read(O/"plan.json")
    assert p["status"]=="MATCHED_BOUNDARY_WEIGHTED_CE_RESEARCH_ONLY" and p["steps"]==12 and p["seed"]==127 and p["batch"]==4
    lease=read(P.Path.home()/".cache/v100-shared-lease/lease.json");name="r32-boundary-weighted-pilot-v1"
    assert lease["project"]=="mt-pruning-platform" and lease["batch"]==lease["unit"]==name and lease["kind"]=="gpu" and "/"+name+".service" in P.Path("/proc/self/cgroup").read_text()
    for lock in (P.Path.home()/".cache/v100-shared-lease/lease.lock",R/"r23-admissions/pipeline.lock",R/"r23-admissions/batch.lock",P.Path.home()/"audio-kg-full-two-r10/manual-full.lock"):
        with lock.open("rb") as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise RuntimeError("required lock not held "+str(lock))
    check(BASE,p["base_sha256"]);check(R/"r28-mask-design/out/mask-robust64.json",p["mask_sha256"]);assert p["focus_weight"]==3.0 and p["arms"]==["ce","boundary_ce"]
    for path,h in p["source_artifacts"].items():check(R/path,h)
    for rr in p["rows"].values():
        for r in rr:
            n=len(r["input_ids"])-r["response_start"];assert 0<n and len(r["input_ids"])<=320 and r["input_ids"][-1]==120025
            assert len(set(r["focus_indices"]))==len(r["focus_indices"]) and all(0<=j<n-1 for j in r["focus_indices"])
            assert bool(r["focus_indices"])==(r["kind"]=="targeted")
    rows={r["id"]:r for r in p["rows"]["train"]};assert len(rows)==12
    for b in p["schedule"]:assert len(b)==len(set(b))==4 and C.Counter(rows[i]["direction"] for i in b)=={"zh-my":2,"my-zh":2}
    assert C.Counter(i for b in p["schedule"] for i in b)=={i:4 for i in rows}
    import torch
    import torch.nn.functional as F
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,0) and "sm_70" in torch.cuda.get_arch_list()
    torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127)
    m=load(BASE,"r32base");reader=m.Reader()
    try:
        model=m.Model(reader);iv=m.inventory(model);assert iv["routed_quantized_linear"]==9024 and len(reader.used)==9649
        params={n:v for n,v in model.named_parameters() if v.requires_grad};assert len(params)==672 and sum(v.numel() for v in params.values())==10076160
        initial={n:v.detach().cpu().clone() for n,v in params.items()};frozen={n:(v,v._version) for n,v in model.named_parameters() if not v.requires_grad}
        def check_frozen():assert all(v._version==ver and v.grad is None for v,ver in frozen.values())
        def terms(b,weighted):
            L=max(len(r["input_ids"]) for r in b);t=torch.full((len(b),L),120025,device="cuda",dtype=torch.long)
            for i,r in enumerate(b):t[i,:len(r["input_ids"])]=torch.tensor(r["input_ids"],device="cuda")
            z=model(t);out=[]
            for i,r in enumerate(b):
                s=r["response_start"];e=len(r["input_ids"]);n=e-s
                v=F.cross_entropy(z[i,s-1:e-1,:],t[i,s:e],reduction="none");ce=v.sum()
                focus=r["focus_indices"];fv=v[focus].sum() if focus else v.new_zeros(())
                obj=ce+(p["focus_weight"]-1)*fv if weighted else ce
                out.append((r["direction"],n,ce,obj,fv,len(focus)))
            return out
        def evaluate():
            model.eval();a={d:[0.,0] for d in ("zh-my","my-zh")}
            with torch.no_grad():
                for r in p["rows"]["holdout"]:
                    for d,n,ce,_,__,___ in terms([r],False):a[d][0]+=float(ce);a[d][1]+=n
            model.train()
            return {d:dict(nll=v[0]/v[1],tokens=v[1]) for d,v in a.items()}
        before=evaluate();print("BASE_HOLDOUT",json.dumps(before),flush=True)
        receipts={}
        for arm in p["arms"]:
            out=O/arm;out.mkdir(mode=0o700)
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                for n,v in params.items():v.copy_(initial[n])
            assert all(torch.equal(v.detach().cpu(),initial[n]) for n,v in params.items())
            torch.manual_seed(127);torch.cuda.manual_seed_all(127);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            opt=torch.optim.AdamW(list(params.values()),lr=p["lr"]);assert len(opt.state)==0
            log=out/"steps.jsonl"
            with log.open("x") as f:
                def emit(x):f.write(json.dumps(x,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno());print(json.dumps(x,allow_nan=False),flush=True)
                for step,ids in enumerate(p["schedule"],1):
                    b=[rows[i] for i in ids];counts={d:sum(len(r["input_ids"])-r["response_start"] for r in b if r["direction"]==d) for d in ("zh-my","my-zh")}
                    weighted=arm=="boundary_ce";focus_counts={d:sum(len(r["focus_indices"]) for r in b if r["direction"]==d) for d in counts}
                    den={d:counts[d]+(p["focus_weight"]-1)*focus_counts[d] if weighted else counts[d] for d in counts}
                    opt.zero_grad(set_to_none=True);loss=0.;stats={d:[0.,0.,0.] for d in counts}
                    for d,n,ce,obj,fv,nf in terms(b,weighted):
                        loss=loss+.5*obj/den[d]
                        stats[d][0]+=float(ce.detach());stats[d][1]+=float(obj.detach());stats[d][2]+=float(fv.detach())
                    assert torch.isfinite(loss).item();lv=float(loss.detach());loss.backward()
                    assert all(v.grad is not None and torch.isfinite(v.grad).all().item() for v in params.values())
                    gn=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(gn) and gn>0
                    lr=p["lr"]*(step/2 if step<=2 else .1+.9*.5*(1+math.cos(math.pi*(step-2)/10)))
                    for g in opt.param_groups:g["lr"]=lr
                    opt.step();torch.cuda.synchronize();check_frozen()
                    emit(dict(arm=arm,step=step,ids=ids,loss=lv,lr=lr,grad_norm=gn,directions={d:{"ce":stats[d][0]/counts[d],"objective":stats[d][1]/den[d],"focus_ce":stats[d][2]/focus_counts[d] if focus_counts[d] else None,"tokens":counts[d],"focus_tokens":focus_counts[d],"weighted_denominator":den[d]} for d in counts},**m.mem()))
                    del loss,ce,obj,fv
            evaluation=evaluate();changed=sum(not torch.equal(v.detach().cpu(),initial[n]) for n,v in params.items());assert changed>0;check_frozen()
            ck=out/"step-000012.pt";tmp=out/".step-000012.tmp"
            state={"schema":2,"step":12,"lr":p["lr"],"config":{"variant":"k64","objective":arm,"seed":127,"steps":12},"base":p["base_sha256"],"plan_sha256":plan_sha,"adapters":{n:v.detach().cpu() for n,v in params.items()},"optimizer":opt.state_dict(),"evaluation":evaluation,"before":before,"purpose":"matched pilot only"}
            with tmp.open("xb") as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
            os.replace(tmp,ck);re=torch.load(ck,map_location="cpu",weights_only=True)
            assert re["plan_sha256"]==plan_sha and all(torch.equal(re["adapters"][n],v.detach().cpu()) for n,v in params.items())
            rec={"status":"COMPLETE_MATCHED_PILOT_ARM_NOT_QUALITY","arm":arm,"plan_sha256":plan_sha,"checkpoint_sha256":sha(ck),"steps_sha256":sha(log),"changed_adapter_tensors":changed,"before":before,"evaluation":evaluation,"peak":m.mem()}
            receipts[arm]=dict(rec,receipt_sha256=dump(out/"receipt.json",rec));print("ARM_COMPLETE",json.dumps(receipts[arm]),flush=True)
            del opt,state,re
        print("PILOT_COMPLETE",dump(O/"complete.json",{"status":"COMPLETE_TWO_MATCHED_PILOT_ARMS_NOT_QUALITY","plan_sha256":plan_sha,"arms":receipts,"inventory":iv}),flush=True)
    finally:reader.close()
if __name__=="__main__":
    run(sys.argv[1])
