"""Bounded K96 ALT SFT research pilot; no native translation-quality claim."""
import argparse, hashlib, importlib.util, json, math, os, pathlib, time
from collections import Counter
P=pathlib.Path
ROOT=P("/home/cc/.cache/mt-pruning")
DATA=ROOT/"r29-alt-pilot-v1"
BASE=ROOT/"r29-alt-pilot-v1/k96/nf4-feasibility-v3.py"
BASE_SHA="69edc6a2427302aa37a88316dcc42b8ebb71f95fcf0094d6bb8ff4640819e2b9"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
COUNTS={"train":dict(zip(DIRS,(16,16,4,4,4,4))),"dev":dict.fromkeys(DIRS,4)}
def need(v,msg):
    if not v: raise RuntimeError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def validate(rows,split):
    need(Counter(r["direction"] for r in rows)==COUNTS[split],"direction counts")
    need(len({r["article"] for r in rows})==len(rows),"unique articles")
    need(len({r["id"] for r in rows})==len(rows),"unique sentence ids")
    for r in rows:
        t,s=r["input_ids"],r["response_start"]
        need(type(s) is int and 1<=s<len(t)<=256,"response boundaries")
        need(5<=len(t)-s<=128 and t[-1]==120025,"target length/eos")
        need(all(type(i) is int and 0<=i<120832 for i in t),"token range")
    return rows
def data():
    manifest=json.loads((DATA/"data-receipt.json").read_text())
    need(manifest["status"]=="ALT_EXPLORATORY_PILOT_DATA_PREPARED","data receipt")
    out={}
    for split in COUNTS:
        p=DATA/(split+".jsonl")
        need(sha(p)==manifest[split+"_sha256"],"dataset digest")
        out[split]=validate([json.loads(x) for x in p.read_text().splitlines()],split)
    need(not ({r["article"] for r in out["train"]}&{r["article"] for r in out["dev"]}),"article overlap")
    return out,sha(DATA/"data-receipt.json")
def selftest():
    for split,counts in COUNTS.items():
        rows=[dict(id=str(n),article=str(n),direction=d,input_ids=[120000,1,2,3,4,5,120025],response_start=2) for n,d in enumerate(d for d,c in counts.items() for _ in range(c))]
        validate(rows,split)
        rows[0]["response_start"]=0
        try: validate(rows,split)
        except RuntimeError: pass
        else: raise AssertionError("invalid boundary accepted")
    print("PASS_OFFLINE_DATA_BOUNDARY_FIXTURE")
def main(args):
    if args.self_test: return selftest()
    import torch
    import torch.nn.functional as F
    need(sha(BASE)==BASE_SHA,"base trainer hash")
    dataset,fingerprint=data()
    run=DATA/"runs"/args.run
    need(args.run.startswith("r29-k96-alt-") and P(args.run).name==args.run,"run name")
    lease=json.loads((P.home()/".cache/v100-shared-lease/lease.json").read_text())
    need(lease["project"]=="mt-pruning-platform" and lease["batch"]==args.run,"shared lease")
    need(torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,0),"V100 sm70")
    need(args.stop_step in (12,24),"bounded step count")
    run.mkdir(parents=True,exist_ok=False)
    spec=importlib.util.spec_from_file_location("base",BASE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127)
    torch.cuda.reset_peak_memory_stats()
    reader=m.Reader();start=time.monotonic()
    try:
        model=m.Model(reader);iv=m.inventory(model)
        need(iv["routed_quantized_linear"]==13536 and len(reader.used)==14161,"K96 inventory")
        params={n:p for n,p in model.named_parameters() if p.requires_grad}
        need(len(params)==672 and sum(p.numel() for p in params.values())==10076160,"adapter inventory")
        need(all(n.endswith((".A",".B")) for n in params),"adapter only")
        frozen=[(p,p._version) for p in model.parameters() if not p.requires_grad]
        opt=torch.optim.AdamW(list(params.values()),lr=1e-4)
        def loss(row):
            t=torch.tensor([row["input_ids"]],device="cuda",dtype=torch.long)
            s=row["response_start"]
            z=model(t)[:,s-1:-1,:].reshape(-1,120832)
            y=t[:,s:].reshape(-1)
            need(z.shape[0]==y.numel(),"target alignment")
            return F.cross_entropy(z,y,reduction="sum"),y.numel()
        def evaluate():
            model.eval();tot={d:[0.,0] for d in DIRS}
            with torch.no_grad():
                for row in dataset["dev"]:
                    v,n=loss(row);v=float(v);need(math.isfinite(v),"finite dev nll")
                    a=tot[row["direction"]];a[0]+=v;a[1]+=n
            return {d:{"nll":v/n,"tokens":n} for d,(v,n) in tot.items()}
        def checkpoint(step,before):
            target=run/f"step-{step}.pt";tmp=run/f".step-{step}.tmp"
            need(not target.exists() and not tmp.exists(),"checkpoint collision")
            torch.save({"step":step,"data":fingerprint,"base":BASE_SHA,"before":before,
                "adapters":{n:p.detach().cpu() for n,p in params.items()},
                "optimizer":opt.state_dict(),"cpu_rng":torch.get_rng_state(),
                "cuda_rng":torch.cuda.get_rng_state(),"schema":1},tmp)
            os.replace(tmp,target)
            print("CHECKPOINT",step,sha(target),flush=True)
            return target
        def restore(path):
            state=torch.load(path,map_location="cpu",weights_only=True)
            need(state["schema"]==1 and state["data"]==fingerprint and state["base"]==BASE_SHA,"resume identity")
            need(state["step"]==12 and set(state["adapters"])==set(params),"resume inventory")
            with torch.no_grad():
                for n,p in params.items(): p.copy_(state["adapters"][n])
            opt.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["cpu_rng"]);torch.cuda.set_rng_state(state["cuda_rng"])
            return state["step"],state["before"]
        step,before=restore(P(args.resume)) if args.resume else (0,evaluate())
        need(step<args.stop_step,"resume must progress")
        print("BASELINE",json.dumps(before),flush=True)
        model.train();results=[]
        for j in range(step,args.stop_step):
            tick=time.monotonic();opt.zero_grad(set_to_none=True)
            rows=dataset["train"][2*j:2*j+2]
            n=sum(len(r["input_ids"])-r["response_start"] for r in rows);total=0.
            for row in rows:
                v,k=loss(row);need(torch.isfinite(v).item(),"finite loss");(v/n).backward();total+=float(v.detach())
            grads=[p.grad for p in params.values()]
            need(all(g is not None and torch.isfinite(g).all().item() for g in grads),"finite gradients")
            grad=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.0));need(math.isfinite(grad) and grad>0,"nonzero finite gradient")
            opt.step();torch.cuda.synchronize()
            need(all(p.grad is None and p._version==v for p,v in frozen),"frozen weights")
            item=dict(step=j+1,nll=total/n,target_tokens=n,grad_norm=grad,seconds=time.monotonic()-tick,**m.mem())
            results.append(item);print("STEP",json.dumps(item),flush=True)
            with (run/"steps.jsonl").open("a") as f:f.write(json.dumps(item)+"\n")
            if j+1 in (12,24): last=checkpoint(j+1,before)
        after=evaluate()
        result={"status":"COMPLETE_PILOT_RESEARCH_NLL_ONLY","step":args.stop_step,"resume":bool(args.resume),
            "data_receipt_sha256":fingerprint,"base_sha256":BASE_SHA,"inventory":iv,"before":before,"after":after,
            "steps":results,"checkpoint_sha256":sha(last),"wall_seconds":time.monotonic()-start,"memory":m.mem(),
            "limitations":"ALT selected dev teacher-forced NLL, not free-running translation, no native export or formal quality acceptance"}
        with (run/"receipt.json").open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
        print("COMPLETE",json.dumps(result),flush=True)
    finally:reader.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--run")
    p.add_argument("--stop-step",type=int,default=24);p.add_argument("--resume")
    main(p.parse_args())
