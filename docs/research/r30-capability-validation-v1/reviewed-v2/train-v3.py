"""K64 sequence-level distillation trainer v3.

Same pinned explicit HYV3 NF4 forward and adapter placement as reviewed-v2/train.py
(rank8 alpha16 on attention q/k/v/o and dense/shared MLP, routed experts frozen),
with three changes needed for real distillation scale:
  * length-bucketed micro-batches (padded with EOS, loss on response tokens only)
    so the per-layer Python expert loop amortizes over several rows;
  * warmup + cosine LR schedule and periodic resumable checkpoints;
  * teacher-NLL dev set (K128 outputs) next to the ALT-reference dev set.
Research NLL only; export must keep the target tensors in F16 (see q4-delta.py).
"""
import argparse,hashlib,importlib.util,json,math,os,pathlib,random,time
P=pathlib.Path
ROOT=P("/home/cc/.cache/mt-pruning")
VARIANTS={"k64":dict(base=ROOT/"r29-k64-qlora-feas-v1/nf4-feasibility-v3.py",sha="277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4",routed=9024,used=9649,params=672,trainable=10076160),
          "k96":dict(base=ROOT/"r29-alt-pilot-v1/k96/nf4-feasibility-v3.py",sha="69edc6a2427302aa37a88316dcc42b8ebb71f95fcf0094d6bb8ff4640819e2b9",routed=13536,used=14161,params=672,trainable=10076160),
          "k64r":dict(base=ROOT/"r30-k64-distill-v2/nf4-v3-router.py",sha="f15dcfcde5738a13acf8e01c6d1cbccf5ba8878f5a2fe3c4a3b19bfb1dfee200",routed=9024,used=9649,params=766,trainable=10870272)}
BASE=VARIANTS["k64"]["base"]
BASE_SHA=VARIANTS["k64"]["sha"]
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en");EOS=120025;V=120832
def need(v,m):
    if not v:raise RuntimeError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_rows(p,max_len):
    rows=[json.loads(x) for x in p.read_text().splitlines()]
    need(len({r["id"] for r in rows})==len(rows),"unique ids "+str(p))
    for r in rows:
        t,s=r["input_ids"],r["response_start"]
        need(type(s) is int and 1<=s<len(t)<=max_len and t[-1]==EOS and EOS not in t[s:-1] and 5<=len(t)-s and r["direction"] in DIRS,"row shape "+r["id"])
        need(all(type(i) is int and 0<=i<V for i in t),"token range "+r["id"])
    return rows
def chunks_for(rows,size,epoch,seed):
    order=sorted(rows,key=lambda r:(len(r["input_ids"]),r["id"]));ch=[order[i:i+size] for i in range(0,len(order),size)]
    random.Random(seed*1009+epoch).shuffle(ch);return ch
def lr_at(step,cfg):
    if step<=cfg["warmup"]:return cfg["lr"]*step/max(1,cfg["warmup"])
    k=(step-cfg["warmup"])/max(1,cfg["total"]-cfg["warmup"]);return cfg["lr"]*(cfg["min_ratio"]+(1-cfg["min_ratio"])*0.5*(1+math.cos(math.pi*min(1.0,k))))
def self_test():
    c=dict(lr=1e-4,warmup=10,total=100,min_ratio=0.1)
    def at(s):return lr_at(s,c)
    need(abs(at(5)-5e-5)<1e-12 and abs(at(10)-1e-4)<1e-12 and abs(at(100)-1e-5)<1e-12 and at(55)<1e-4 and at(55)>1e-5,"schedule")
    rows=[dict(id=str(i),direction="zh-my",input_ids=[1,2,3,4,5,6,7,8]+[EOS]*i,response_start=3) for i in range(10)]
    ch=chunks_for(rows,3,0,1);need(sorted(len(c) for c in ch)==[1,3,3,3] and all(max(len(r["input_ids"]) for r in c)-min(len(r["input_ids"]) for r in c)<=3 for c in ch),"bucketing")
    print("PASS_OFFLINE_SCHEDULE_AND_BUCKET_FIXTURE")
def main(args):
    if args.self_test:return self_test()
    import torch
    import torch.nn.functional as F
    global BASE,BASE_SHA
    var=VARIANTS[args.variant];BASE=var["base"];BASE_SHA=var["sha"]
    need(sha(BASE)==BASE_SHA,"base trainer hash")
    run=(P(args.run) if "/" in args.run else ROOT/"r30-distill-v3/runs"/args.run);need(run.parent==ROOT/"r30-distill-v3/runs" and run.name.startswith("r30-") and P(run.name).name==run.name,"run path")
    lease=json.loads((P.home()/".cache/v100-shared-lease/lease.json").read_text())
    need(lease["project"]=="mt-pruning-platform" and lease["batch"]==run.name and lease["unit"]==run.name and lease["kind"]=="gpu","shared lease")
    need("/"+run.name+".service" in P("/proc/self/cgroup").read_text(),"lease unit")
    need(torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,0),"V100 sm70")
    train=load_rows(P(args.train),args.max_len);devs={n:load_rows(P(p),512) for n,p in (x.split("=",1) for x in args.dev)}
    need(not ({r["article"] for r in train if "article" in r}&{r["article"] for d in devs.values() for r in d if "article" in r}),"train/dev article overlap")
    cfg=dict(lr=args.lr,warmup=args.warmup,total=args.steps,min_ratio=args.min_ratio,batch=args.batch,accum=args.accum,seed=args.seed,variant=args.variant)
    resume=P(args.resume) if args.resume else None
    if resume:need(run.is_dir() and (run/"steps.jsonl").exists(),"resume run directory")
    else:need(not run.exists(),"fresh run directory")
    run.mkdir(parents=True,mode=0o700,exist_ok=True)
    spec=importlib.util.spec_from_file_location("base",BASE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    torch.set_num_threads(4);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);torch.cuda.reset_peak_memory_stats()
    reader=m.Reader();start=time.monotonic();log=(run/("steps.jsonl" if not args.eval_only else "eval-only-%s.log"%P(args.resume).stem)).open("a",encoding="utf-8")
    def out(**x):log.write(json.dumps(x)+"\n");log.flush();os.fsync(log.fileno());print("STEP",json.dumps(x),flush=True)
    try:
        model=m.Model(reader);iv=m.inventory(model)
        need(iv["routed_quantized_linear"]==var["routed"] and len(reader.used)==var["used"],"K inventory")
        params={n:p for n,p in model.named_parameters() if p.requires_grad}
        need(len(params)==var["params"] and sum(p.numel() for p in params.values())==var["trainable"] and all(n.endswith((".A",".B",".Ar",".Br")) for n in params),"adapter inventory")
        frozen=[(p,p._version) for p in model.parameters() if not p.requires_grad]
        opt=torch.optim.AdamW(list(params.values()),lr=args.lr)
        def batch_terms(chunk):
            n=max(len(r["input_ids"]) for r in chunk);t=torch.full((len(chunk),n),EOS,device="cuda",dtype=torch.long)
            for i,r in enumerate(chunk):t[i,:len(r["input_ids"])]=torch.tensor(r["input_ids"],device="cuda")
            z=model(t);terms=[]
            for i,r in enumerate(chunk):
                s=r["response_start"];L=len(r["input_ids"])
                v=F.cross_entropy(z[i,s-1:L-1,:].reshape(-1,V),t[i,s:L],reduction="sum")
                need(torch.isfinite(v).item(),"finite loss");terms.append((r,v))
            return terms
        def evaluate():
            model.eval();res={}
            with torch.no_grad():
                for name,rows in devs.items():
                    tot={d:[0.,0] for d in DIRS}
                    for i in range(0,len(rows),args.batch):
                        for r,v in batch_terms(sorted(rows[i:i+args.batch],key=lambda r:len(r["input_ids"]))):
                            a=tot[r["direction"]];a[0]+=float(v);a[1]+=len(r["input_ids"])-r["response_start"]
                    res[name]={d:{"nll":v/n,"tokens":n} for d,(v,n) in tot.items()}
            model.train();return res
        def checkpoint(step,before):
            target=run/f"step-{step:04d}.pt";tmp=run/f".step-{step:04d}.tmp"
            need(not target.exists() and not tmp.exists(),"checkpoint collision")
            torch.save(dict(schema=2,step=step,lr=args.lr,config=cfg,base=BASE_SHA,train_sha256=sha(P(args.train)),devs={n:sha(P(p)) for n,p in (x.split("=",1) for x in args.dev)},before=before,adapters={n:p.detach().cpu() for n,p in params.items()},optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),resume_from=sha(resume) if resume else None),tmp)
            os.replace(tmp,target);out(event="CHECKPOINT",step=step,sha256=sha(target),**m.mem());return target
        step=0;before=None
        if resume:
            state=torch.load(resume,map_location="cpu",weights_only=True)
            need(state["schema"]==2 and state["base"]==BASE_SHA and state["config"]["lr"]==args.lr and state["config"]["batch"]==args.batch and state["config"]["accum"]==args.accum and state["config"]["seed"]==args.seed and state["config"]["variant"]==args.variant and state["train_sha256"]==sha(P(args.train)),"resume identity")
            with torch.no_grad():
                for n,p in params.items():p.copy_(state["adapters"][n])
            opt.load_state_dict(state["optimizer"]);torch.set_rng_state(state["cpu_rng"]);torch.cuda.set_rng_state(state["cuda_rng"]);step=state["step"];before=state["before"]
            need(step<args.steps,"resume must progress");out(event="RESUMED",step=step)
            if args.eval_only:args.steps=step   # --eval-only: restore a checkpoint, measure dev NLL, write receipt-eval.json, no training
        else:before=evaluate();out(event="BASELINE",dev=json.dumps(before))
        model.train();epoch=0;saves=set(int(x) for x in args.save.split(",") if x);tick=time.monotonic();done=0
        while step<args.steps:
            chunks=chunks_for(train,args.batch,epoch,args.seed);pending=0;gt=0.;gk=0
            for chunk in chunks:
                if step>=args.steps:break
                terms=batch_terms(chunk);v=sum(t[1] for t in terms);k=sum(len(r["input_ids"])-r["response_start"] for r,_ in terms);(v/k).backward();pending+=1;gt+=float(v.detach());gk+=k;done+=len(chunk)
                if pending>=args.accum:
                    step+=1
                    for g in opt.param_groups:g["lr"]=lr_at(step,cfg)
                    grads=[p.grad for p in params.values()]
                    need(all(g is not None and torch.isfinite(g).all().item() for g in grads),"finite gradients")
                    grad=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.0));need(math.isfinite(grad) and grad>0,"nonzero finite gradient")
                    opt.step();torch.cuda.synchronize()
                    need(all(p.grad is None and p._version==ver for p,ver in frozen),"frozen weights")
                    out(event="STEP",step=step,epoch=epoch,lr=lr_at(step,cfg),train_nll=gt/gk,rows=done,target_tokens=gk,grad_norm=grad,seconds=time.monotonic()-tick,**m.mem())
                    tick=time.monotonic();pending=0;gt=0.;gk=0
                    if step in saves or step==args.steps:checkpoint(step,before)
            epoch+=1
            if step<args.steps and epoch>args.steps*args.accum*args.batch/max(1,len(train))+2:raise RuntimeError("no progress")
        after=evaluate();last=run/f"step-{step:04d}.pt"
        result=dict(status="COMPLETE_DISTILL_V3_RESEARCH_NLL_ONLY" if not args.eval_only else "EVAL_ONLY_CHECKPOINT_NLL_RESEARCH",run=run.name,steps=step,epochs=epoch,rows=len(train),config=cfg,resume_from=sha(resume) if resume else None,train_sha256=sha(P(args.train)),devs={n:sha(P(p)) for n,p in (x.split("=",1) for x in args.dev)},base_sha256=BASE_SHA,inventory=iv,before=before,after=after,checkpoints={p.name:sha(p) for p in sorted(run.glob("step-*.pt"))},wall_seconds=time.monotonic()-start,memory=m.mem(),limitations="Teacher-forced NLL on small dev sets; no translation-quality claim. Export must keep target tensors in F16.")
        rname="receipt.json" if not (run/"receipt.json").exists() else "receipt-resumed-%04d.json"%step   # a resumed/extended run keeps its first receipt
        with (run/("receipt-eval-%04d.json"%step if args.eval_only else rname)).open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
        print("COMPLETE",run.name,json.dumps(dict(steps=step,wall=result["wall_seconds"],before=before,after=after)),flush=True)
    finally:reader.close();log.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--run");p.add_argument("--train");p.add_argument("--dev",action="append",default=[])
    p.add_argument("--steps",type=int);p.add_argument("--lr",type=float);p.add_argument("--warmup",type=int,default=10);p.add_argument("--min-ratio",type=float,default=0.1)
    p.add_argument("--batch",type=int,default=4);p.add_argument("--accum",type=int,default=1);p.add_argument("--seed",type=int,default=127);p.add_argument("--max-len",type=int,default=320)
    p.add_argument("--save",default="");p.add_argument("--resume");p.add_argument("--eval-only",action="store_true");p.add_argument("--variant",choices=["k64","k96","k64r"],default="k64");a=p.parse_args();main(a)
