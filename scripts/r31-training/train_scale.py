"""Pinned, direction-balanced, resumable K64 sequence-level distillation.
Only run an independently admitted plan. One optimizer step = 2 rows/direction,
split into paired microbatches when sequence length exceeds 320 tokens.
Reuses the pinned existing SM70 NF4 implementation and robust64 mask.
"""
import argparse,collections as C,hashlib,importlib.util,json,math,os,pathlib as P,random,time
from assemble_approved import atomic_files,valid_tokens
from prepare_scale import need,sha,read,rows,save,DIRECTIONS,EOS,V
BASE_SHA="277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4"
MASK_SHA="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3"
CONTROL_SHA="de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d"
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def hash_obj(x):return hashlib.sha256(canon(x)).hexdigest()
def verify_path(p,h):need(sha(p)==h,"hash pin "+str(p));return p
def batch_plan(train,seed,epoch):
    # no oversampling; exact balanced cardinality; 4 rows per update.
    by={d:sorted((r for r in train if r["direction"]==d),key=lambda r:(len(r["input_ids"]),r["id"])) for d in DIRECTIONS}
    n=len(by[DIRECTIONS[0]])
    need(n==len(by[DIRECTIONS[1]]) and n>=2 and n%2==0,"even balanced counts")
    blocks=[by[DIRECTIONS[0]][i:i+2]+by[DIRECTIONS[1]][i:i+2] for i in range(0,n,2)]
    random.Random(seed*1009+epoch*17).shuffle(blocks)
    return blocks
def microbatches(block,limit=320):
    need(C.Counter(r["direction"] for r in block)=={"zh-my":2,"my-zh":2},"paired block")
    if max(len(r["input_ids"]) for r in block)<=limit:return [block]
    a=[r for r in block if r["direction"]=="zh-my"];b=[r for r in block if r["direction"]=="my-zh"]
    return [[a[0],b[0]],[a[1],b[1]]]
def response_counts(block):
    return {d:sum(len(r["input_ids"])-r["response_start"] for r in block if r["direction"]==d) for d in DIRECTIONS}
def lr_at(step,c):
    if step<=c["warmup"]:return c["lr"]*step/max(1,c["warmup"])
    q=min(1.,(step-c["warmup"])/max(1,c["total"]-c["warmup"]))
    return c["lr"]*(c["min_ratio"]+(1-c["min_ratio"])*.5*(1+math.cos(math.pi*q)))
def self_test():
    a=[{"id":d+str(i),"direction":d,"input_ids":list(range(100 if i<2 else 400)),"response_start":3} for d in DIRECTIONS for i in range(8)]
    q=batch_plan(a,127,0)
    need(len(q)==4 and len({r["id"] for b in q for r in b})==16,"epoch coverage")
    need(q==batch_plan(a,127,0),"deterministic")
    need(all(C.Counter(r["direction"] for r in b)=={"zh-my":2,"my-zh":2} for b in q),"balance")
    for b in q:
        cc=response_counts(b)
        need({d:sum(response_counts(m)[d] for m in microbatches(b)) for d in DIRECTIONS}==cc,"microbatch weight")
    c=dict(lr=1e-4,warmup=10,total=100,min_ratio=.1)
    need(abs(lr_at(100,c)-1e-5)<1e-12,"schedule end")
    print("PASS_SCALE_SCHEDULE_MICROBATCH_FIXTURE")
def load_gate(plan_path,plan_sha,admission_path,admission_sha,root):
    plan=read(verify_path(plan_path,plan_sha));ad=read(verify_path(admission_path,admission_sha))
    need(ad.get("verdict")=="ACCEPT_TRAINING_EXECUTION" and ad.get("plan_sha256")==plan_sha and ad.get("independent_review_receipt") and ad.get("rights_verified") is True and ad.get("semantic_data_verified") is True,"execution admission missing")
    need(plan["variant"]=="k64" and plan["mask_sha256"]==MASK_SHA and plan["base_sha256"]==BASE_SHA and plan["control_sha256"]==CONTROL_SHA,"fixed model identity")
    code_dir=P.Path(__file__).resolve().parent
    for name in ("train_scale.py","assemble_approved.py","prepare_scale.py"):
        need(plan["code_hashes"][name]==sha(code_dir/name),"code identity "+name)
    data=P.Path(plan["dataset_dir"]);mp=data/"dataset-manifest.json";m=read(verify_path(mp,plan["dataset_manifest_sha256"]))
    need(ad["dataset_manifest_sha256"]==plan["dataset_manifest_sha256"] and m["status"]=="REVIEW_SELECTED_DATASET_PENDING_EXECUTION_ADMISSION","dataset admission")
    atomic_files(m,data);need(m["max_len"]==plan["max_len"] and plan["max_len"] in (320,512,1024),"length config")
    # 512/1024 and paired long microbatch require actual CUDA qualification recorded by reviewer.
    need(plan["max_len"]<=ad.get("qualified_max_len",0) and ad.get("qualified_paired_microbatch") is True and ad.get("qualified_batch4_320") is True,"length/memory qualification missing")
    qual=P.Path(ad["memory_receipt_path"]);need(sha(qual)==ad["memory_receipt_sha256"],"memory receipt digest");q=read(qual)
    need(q["status"]=="PASS_SYNTHETIC_K64_MEMORY_QUALIFICATION" and q["base_sha256"]==BASE_SHA and q["mask_sha256"]==MASK_SHA and q["qualified_max_len"]>=plan["max_len"] and q["batch4_320_pass"] is True,"memory receipt contract")
    tr=rows(data/"train.jsonl");dv=rows(data/"dev.jsonl")
    for rr in (tr,dv):
        need(len({r["id"] for r in rr})==len(rr),"duplicate IDs")
        for r in rr:valid_tokens(r,plan["max_len"])
    c=C.Counter(r["direction"] for r in tr)
    need(c["zh-my"]==c["my-zh"] and 1000<=c["zh-my"]<=1700 and c["zh-my"]%2==0,"balanced >=2000 rows")
    need(C.Counter(r["direction"] for r in dv)=={"zh-my":200,"my-zh":200},"400 reviewed dev")
    need(not ({r["id"] for r in tr}&{r["id"] for r in dv}) and not ({r["article"] for r in tr}&{r["article"] for r in dv}),"train/dev isolation")
    n=len(tr)//4;epochs=plan["epochs"]
    need(epochs in (1,2) and plan["total_steps"]==n*epochs and 0<plan["warmup"]<plan["total_steps"] and 5e-5<=plan["lr"]<=1e-4,"training bounds")
    need(plan["batch"]==4 and plan["seed"]==127 and plan["min_ratio"]==.1,"fixed optimizer config")
    need(plan["run"].startswith("r30-r31-scale-") and P.Path(plan["run"]).name==plan["run"],"run name")
    return plan,ad,m,tr,dv
def atomic_json(p,x):
    tmp=p.with_name("."+p.name+".tmp")
    with tmp.open("x",encoding="utf-8") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    need(not p.exists(),"receipt collision")
    os.replace(tmp,p)
def durable_checkpoint(run,state,torch):
    step=state["step"];p=run/f"step-{step:06d}.pt";r=run/f"step-{step:06d}.json";tmp=p.with_name("."+p.name+".tmp")
    need(not p.exists() and not r.exists() and not tmp.exists(),"checkpoint collision; inspect partial before retry")
    with tmp.open("xb") as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
    atomic_json(r,{"step":step,"sha256":sha(p),"plan_sha256":state["plan_sha256"],"schedule_sha256":state["schedule_sha256"]})
    fd=os.open(run,os.O_RDONLY);os.fsync(fd);os.close(fd)
    return p
def latest_checkpoint(run,plan_sha,schedule_sha):
    rs=sorted(run.glob("step-*.json"))
    pts=set(run.glob("step-*.pt"))
    need(not list(run.glob(".step-*.tmp")),"uncommitted checkpoint tmp")
    need(pts=={p.with_suffix(".pt") for p in rs},"checkpoint without receipt")
    if not rs:return None
    r=read(rs[-1]);p=rs[-1].with_suffix(".pt")
    need(r["plan_sha256"]==plan_sha and r["schedule_sha256"]==schedule_sha and r["step"]==int(p.stem.split("-")[1]) and sha(p)==r["sha256"],"checkpoint receipt")
    return p
def response_terms(model,b,torch):
    import torch.nn.functional as F
    L=max(len(r["input_ids"]) for r in b)
    t=torch.full((len(b),L),EOS,dtype=torch.long,device="cuda")
    for i,r in enumerate(b):t[i,:len(r["input_ids"])]=torch.tensor(r["input_ids"],device="cuda")
    z=model(t);result=[]
    for i,r in enumerate(b):
        s=r["response_start"];l=len(r["input_ids"])
        ce=F.cross_entropy(z[i,s-1:l-1,:].reshape(-1,V),t[i,s:l],reduction="sum")
        need(torch.isfinite(ce).item(),"nonfinite CE")
        result.append((r["direction"],ce,l-s))
    return result

def main(a):
    R=P.Path(a.root)
    plan_sha=a.plan_sha;plan,ad,man,train,dev=load_gate(P.Path(a.plan),plan_sha,P.Path(a.admission),a.admission_sha,R)
    n=len(train)//4;total=plan["total_steps"];schedule=[batch_plan(train,127,e) for e in range(plan["epochs"])]
    sh=hash_obj([[[r["id"] for r in b] for b in q] for q in schedule])
    cfg={"variant":"k64","objective":"equal_direction_token_ce","batch":4,"accum":1,"seed":127,"lr":plan["lr"],"warmup":plan["warmup"],"total":total,"min_ratio":.1,"mask_sha256":MASK_SHA,"max_len":plan["max_len"]}
    if a.preflight:
        print(json.dumps({"status":"APPROVED_PLAN_PREFLIGHT_ONLY","train":len(train),"dev":len(dev),"steps_per_epoch":n,"total_steps":total,"schedule_sha256":sh,"long_microbatch_steps":sum(len(microbatches(b))>1 for q in schedule for b in q)}));return
    # The host lease is checked before importing torch or loading any model.
    lease=read(P.Path.home()/".cache/v100-shared-lease/lease.json")
    need(lease["project"]=="mt-pruning-platform" and lease["kind"]=="gpu" and lease["batch"]==lease["unit"]==plan["run"] and "/"+plan["run"]+".service" in P.Path("/proc/self/cgroup").read_text(),"exclusive GPU lease/unit")
    import fcntl
    for lock in (P.Path.home()/".cache/v100-shared-lease/lease.lock",R/"r23-admissions/pipeline.lock",R/"r23-admissions/batch.lock",P.Path.home()/"audio-kg-full-two-r10/manual-full.lock"):
        with lock.open("rb") as h:
            try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise RuntimeError("required lease lock is not held "+str(lock))
    base=verify_path(R/"r29-k64-qlora-feas-v1/nf4-feasibility-v3.py",BASE_SHA)
    verify_path(R/"r28-mask-design/out/mask-robust64.json",MASK_SHA)
    import torch
    import torch.nn.functional as F
    need(torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,0) and "sm_70" in torch.cuda.get_arch_list(),"actual V100 SM70")
    run=R/"r30-distill-v3/runs"/plan["run"]
    if not run.exists():
        run.mkdir(mode=0o700);save(run/"identity.json",{"plan_sha256":plan_sha,"admission_sha256":a.admission_sha,"schedule_sha256":sh,"config":cfg})
    need(read(run/"identity.json")=={"plan_sha256":plan_sha,"admission_sha256":a.admission_sha,"schedule_sha256":sh,"config":cfg},"resume plan identity")
    ck=latest_checkpoint(run,plan_sha,sh);start=int(ck.stem.split("-")[1]) if ck else 0
    end=a.stop_at;need(start<end<=total and end-start<=150,"bounded segment <=150 optimizer steps")
    # Planned quality checkpoints at half/whole epochs; every segment end has durable state.
    eval_steps={max(1,round(n*f/2)) for f in range(1,plan["epochs"]*2+1)}
    spec=importlib.util.spec_from_file_location("base",base);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127);torch.cuda.reset_peak_memory_stats()
    reader=m.Reader();tic=time.monotonic()
    try:
        model=m.Model(reader);iv=m.inventory(model)
        need(iv["routed_quantized_linear"]==9024 and len(reader.used)==9649,"K64 inventory")
        params={k:p for k,p in model.named_parameters() if p.requires_grad}
        need(len(params)==672 and sum(p.numel() for p in params.values())==10076160 and all(k.endswith((".A",".B")) for k in params),"adapter inventory")
        frozen=[(p,p._version) for p in model.parameters() if not p.requires_grad]
        opt=torch.optim.AdamW(list(params.values()),lr=cfg["lr"])
        data=P.Path(plan["dataset_dir"]);train_sha=man["files"]["train.jsonl"]["sha256"];dev_sha=man["files"]["dev.jsonl"]["sha256"]
        def terms(b):return response_terms(model,b,torch)
        def eval_dev():
            model.eval();sums={d:[0.,0] for d in DIRECTIONS}
            with torch.no_grad():
                for b in batch_plan(dev,127,0):
                    for mb in microbatches(b):
                        for d,x,k in terms(mb):sums[d][0]+=float(x);sums[d][1]+=k
            model.train();return {d:{"nll":x/k,"tokens":k} for d,(x,k) in sums.items()}
        before=None
        if ck:
            s=torch.load(ck,map_location="cpu",weights_only=True)
            need(s["schema"]==2 and s["step"]==start and s["base"]==BASE_SHA and s["config"]==cfg and s["plan_sha256"]==plan_sha and s["schedule_sha256"]==sh and s["train_sha256"]==train_sha and s["devs"]=={"wave01":dev_sha},"checkpoint compatibility")
            need(set(s["adapters"])==set(params),"checkpoint adapter set")
            with torch.no_grad():
                for k,p in params.items():
                    z=s["adapters"][k];need(z.shape==p.shape and z.dtype==p.dtype and torch.isfinite(z).all().item(),"adapter tensor");p.copy_(z)
            opt.load_state_dict(s["optimizer"])
            torch.set_rng_state(s["cpu_rng"]);torch.cuda.set_rng_state(s["cuda_rng"]);before=s["before"]
        else:before=eval_dev()
        log=run/f"segment-{start:06d}-{end:06d}-{time.time_ns()}.jsonl"
        with log.open("x",encoding="utf-8") as f:
            def out(x):f.write(json.dumps(x,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno());print(json.dumps(x),flush=True)
            out({"event":"SEGMENT_BEGIN","start":start,"end":end,"baseline":before,"schedule_sha256":sh,"inventory":iv})
            model.train()
            for step in range(start+1,end+1):
                b=schedule[(step-1)//n][(step-1)%n];counts=response_counts(b);sums={d:0. for d in DIRECTIONS}
                opt.zero_grad(set_to_none=True)
                # Each microbatch contributes to the same full-update directional denominator.
                for mb in microbatches(b):
                    loss=0.
                    for d,ce,k in terms(mb):loss=loss+0.5*ce/counts[d];sums[d]+=float(ce.detach())
                    loss.backward();del loss,ce
                gs=[p.grad for p in params.values()]
                need(all(g is not None and torch.isfinite(g).all().item() for g in gs),"gradient finite")
                grad=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.0));need(math.isfinite(grad) and grad>0,"gradient norm")
                for g in opt.param_groups:g["lr"]=lr_at(step,cfg)
                opt.step();torch.cuda.synchronize()
                need(all(p.grad is None and p._version==v for p,v in frozen),"frozen base")
                out({"event":"STEP","step":step,"epoch":(step-1)//n,"ids":[r["id"] for r in b],"lr":lr_at(step,cfg),"direction_tokens":counts,"direction_nll":{d:sums[d]/counts[d] for d in DIRECTIONS},"grad_norm":grad,**m.mem()})
                if step in eval_steps or step==end or step%50==0:
                    evaluation=eval_dev() if step in eval_steps else None
                    # schema 2 preserves existing robust64 exporter compatibility.
                    state={"schema":2,"step":step,"lr":cfg["lr"],"config":cfg,"base":BASE_SHA,"plan_sha256":plan_sha,"schedule_sha256":sh,"train_sha256":train_sha,"devs":{"wave01":dev_sha},"before":before,"evaluation":evaluation,"adapters":{k:p.detach().cpu() for k,p in params.items()},"optimizer":opt.state_dict(),"cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state()}
                    p=durable_checkpoint(run,state,torch);out({"event":"CHECKPOINT","step":step,"sha256":sha(p),"dev":evaluation})
            out({"event":"SEGMENT_COMPLETE","step":end,"total_steps":total,"wall_seconds":time.monotonic()-tic})
        if end==total:atomic_json(run/"complete.json",{"status":"TRAINING_COMPLETE_RESEARCH_ONLY_NOT_QUALITY","plan_sha256":plan_sha,"schedule_sha256":sh,"step":end,"last_checkpoint_sha256":sha(p)})
    finally:reader.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--preflight",action="store_true")
    for k in ("root","plan","plan-sha","admission","admission-sha"):p.add_argument("--"+k)
    p.add_argument("--stop-at",type=int);a=p.parse_args()
    if a.self_test:self_test()
    else:main(a)
