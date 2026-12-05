"""R32 bounded matched CE vs CE+KD pilot; selected source-faithful historical targets.
One new namespace, identical init/schedule, no release claim.
"""
import pathlib as P,json,hashlib,sys,math,collections as C,importlib.util,fcntl,time,random,os
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";W=D/"teacher-cache-v1";O=D/"matched-pilot-v1"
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
def cache_rows():
    check(W/"plan.json","31a730159ee65e1c23a574e704f0c3610b932d6ae868169d8ee36c7a3a0a3123")
    check(W/"sparse-targets.json","1bc0cbf29bf79218bac0b2acc2ed813e236cc91d4c4a43d4d0ebd23eb32b1897")
    check(W/"complete.json","26a706ceb12ed269c082d40cd2e964e75ecd6e2440b7666760fd09f8d4623af5")
    p=read(W/"plan.json");c=read(W/"sparse-targets.json");assert c["temperature"]==1.0 and c["top_k"]==64 and c["plan_sha256"]==sha(W/"plan.json")
    by={r["id"]:r for r in c["rows"]}
    for r in p["rows"]:
        q=by[r["id"]];s=r["response_start"];ids=r["input_ids"]
        assert q["sequence_sha256"]==hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest() and q["response_start"]==s and q["direction"]==r["direction"] and q["split"]==r["split"]
        assert [x["target_token"] for x in q["targets"]]==ids[s:] and ids[-1]==120025 and len(ids)<=320
        for i,t in enumerate(q["targets"]):
            assert t["position"]==s+i-1 and len(t["ids"])==len(set(t["ids"]))==len(t["top_logp"])==64
            assert all(math.isfinite(v) and v<=1e-9 for v in t["top_logp"]+[t["tail_logp"]]) and abs(sum(math.exp(x) for x in t["top_logp"]+[t["tail_logp"]])-1)<1e-9
    return {r["id"]:r for r in p["rows"]},by
def prepare():
    src,by=cache_rows()
    # Direct source-target inspection, scoped mechanism targets only, not native-speaker release review.
    choices={
    "train":{
    "88162.11293":"Bush dissatisfaction and bill result retained",
    "79857.12465":"RAF association and Battle of Britain display retained; minor wording",
    "111584.19317":"document signing and Russian security council attribution preserved",
    "52431.7530":"Sunday and following week, uncertainty and electricity retained",
    "66363.9414":"rhino leaving bushes and sniffing camera/equipment retained",
    "65593.13834":"Virginia police attribution, four classrooms and stairwell retained",
    "78430.5299":"disclosure and Finnish group relationship retained",
    "73440.1405":"360 degree penalty and team action retained; literal phrasing",
    "103550.11899":"teacher union secretary, heart attack and age56 retained",
    "9058.8162":"source says 18th century; preserve source rather than conflicting ALT reference",
    "78025.12969":"source says Thursday; twins age11 and injury retained; transliteration approximate",
    "37293.11263":"poll, worse performance and about40 seats retained"},
    "holdout":{
    "245885.9753":"date, 87 points, year and match participants retained",
    "190592.18891":"satellite climate change research preserved",
    "335883.3636":"gallery officials unable to determine value of stolen works",
    "31106.13290":"literal source account of jumping from windows and deaths retained; awkward original"}
    }
    rows={}
    for split,items in choices.items():
        rows[split]=[]
        for k,note in items.items():
            r=src["t:SNT."+k];assert split!="train" or r["split"]=="train"
            rows[split].append(dict(r,review_note=note,experiment_split=split))
    # Original cache's train/holdout candidates can be narrowed; never promote original holdout to train.
    assert C.Counter(r["direction"] for r in rows["train"])=={"zh-my":6,"my-zh":6}
    assert C.Counter(r["direction"] for r in rows["holdout"])=={"zh-my":2,"my-zh":2}
    assert len({r["article"] for a in rows.values() for r in a})==16
    # Matched short pilot to avoid 50-100 updates on twelve examples.
    bydir={d:sorted([r for r in rows["train"] if r["direction"]==d],key=lambda r:(len(r["input_ids"]),r["id"])) for d in ("zh-my","my-zh")}
    schedule=[]
    for e in range(4):
        b=[[r["id"] for r in bydir["zh-my"][i:i+2]+bydir["my-zh"][i:i+2]] for i in (0,2,4)]
        random.Random(127*1009+e*17).shuffle(b);schedule.extend(b)
    assert len(schedule)==12
    O.mkdir(mode=0o700)
    z={"status":"BOUNDED_MATCHED_MECHANISM_PILOT_NOT_RELEASE_ADMISSION","source_cache_sha256":sha(W/"sparse-targets.json"),"source_plan_sha256":sha(W/"plan.json"),"base_sha256":"277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4","mask_sha256":"b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3","loss_sha256":"033ab03112ce44015efe7f92db1d0ee704d3fe293814fe3584601a99b544575c","observed_backward_sha256":"76c803fe372fa2b2fa22f054f44f7dc18da7ad31f515daef906677f635046481","rows":rows,"schedule":schedule,"seed":127,"lr":5e-5,"warmup":2,"steps":12,"min_ratio":.1,"batch":4,"direction_weights":[.5,.5],"arms":["ce","ce_plus_kd"],"kd_weight":.5,"temperature":1.0,"limits":"Research mechanism only, direct builder semantic screening of selected historical K128 outputs; source ambiguities and style remain, no independent semantic qualification. 12 steps / 4 epochs on 12 rows; not 50-100-step quality trial. Holdout is 4 disjoint articles, not independent release evaluation. Use fresh base LoRA and fresh optimizer, no historical checkpoint resume; only deploy evaluate if both arms complete."}
    print("PILOT_PLAN",dump(O/"plan.json",z),flush=True)
def run(plan_sha):
    check(O/"plan.json",plan_sha);p=read(O/"plan.json")
    assert p["status"]=="BOUNDED_MATCHED_MECHANISM_PILOT_NOT_RELEASE_ADMISSION" and p["steps"]==12 and p["seed"]==127 and p["batch"]==4
    lease=read(P.Path.home()/".cache/v100-shared-lease/lease.json");name="r32-matched-kd-pilot-v1"
    assert lease["project"]=="mt-pruning-platform" and lease["batch"]==lease["unit"]==name and lease["kind"]=="gpu" and "/"+name+".service" in P.Path("/proc/self/cgroup").read_text()
    for lock in (P.Path.home()/".cache/v100-shared-lease/lease.lock",R/"r23-admissions/pipeline.lock",R/"r23-admissions/batch.lock",P.Path.home()/"audio-kg-full-two-r10/manual-full.lock"):
        with lock.open("rb") as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise RuntimeError("required lock not held "+str(lock))
    check(BASE,p["base_sha256"]);check(R/"r28-mask-design/out/mask-robust64.json",p["mask_sha256"]);check(D/"sparse_kd.py",p["loss_sha256"]);check(D/"kd-backward-v2/observed-result.json",p["observed_backward_sha256"])
    src,by=cache_rows()
    for split,rr in p["rows"].items():
        for r in rr:assert {k:r[k] for k in src[r["id"]]}==src[r["id"]]
    rows={r["id"]:r for r in p["rows"]["train"]};assert len(rows)==12
    for b in p["schedule"]:assert len(b)==len(set(b))==4 and C.Counter(rows[i]["direction"] for i in b)=={"zh-my":2,"my-zh":2}
    assert C.Counter(i for b in p["schedule"] for i in b)=={i:4 for i in rows}
    import torch
    import torch.nn.functional as F
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,0) and "sm_70" in torch.cuda.get_arch_list()
    torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127)
    m=load(BASE,"r32base");kd=load(D/"sparse_kd.py","r32kd");reader=m.Reader()
    try:
        model=m.Model(reader);iv=m.inventory(model);assert iv["routed_quantized_linear"]==9024 and len(reader.used)==9649
        params={n:v for n,v in model.named_parameters() if v.requires_grad};assert len(params)==672 and sum(v.numel() for v in params.values())==10076160
        initial={n:v.detach().cpu().clone() for n,v in params.items()};frozen={n:(v,v._version) for n,v in model.named_parameters() if not v.requires_grad}
        def check_frozen():assert all(v._version==ver and v.grad is None for v,ver in frozen.values())
        def terms(b,use_kd):
            L=max(len(r["input_ids"]) for r in b);t=torch.full((len(b),L),120025,device="cuda",dtype=torch.long)
            for i,r in enumerate(b):t[i,:len(r["input_ids"])]=torch.tensor(r["input_ids"],device="cuda")
            z=model(t);out=[]
            for i,r in enumerate(b):
                s=r["response_start"];e=len(r["input_ids"]);zz=z[i,s-1:e-1,:];n=e-s
                ce=F.cross_entropy(zz,t[i,s:e],reduction="sum");k=None
                if use_kd:
                    q=by[r["id"]]["targets"];ids=torch.tensor([x["ids"] for x in q],device="cuda",dtype=torch.long);lp=torch.tensor([x["top_logp"] for x in q],device="cuda",dtype=torch.float32);tail=torch.tensor([x["tail_logp"] for x in q],device="cuda",dtype=torch.float32)
                    k=sum(kd.coarse_kd(zz[j:j+32],ids[j:j+32],lp[j:j+32],tail[j:j+32]) for j in range(0,n,32))
                out.append((r["direction"],n,ce,k))
            return out
        def evaluate():
            model.eval();a={d:[0.,0.,0] for d in ("zh-my","my-zh")}
            with torch.no_grad():
                for r in p["rows"]["holdout"]:
                    for d,n,ce,k in terms([r],True):a[d][0]+=float(ce);a[d][1]+=float(k);a[d][2]+=n
            model.train()
            return {d:dict(nll=v[0]/v[2],kd=v[1]/v[2],tokens=v[2]) for d,v in a.items()}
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
                    opt.zero_grad(set_to_none=True);loss=0.;stats={d:[0.,0.] for d in counts}
                    for d,n,ce,k in terms(b,arm=="ce_plus_kd"):
                        loss=loss+.5*(ce if k is None else .5*ce+.5*k)/counts[d]
                        stats[d][0]+=float(ce.detach());stats[d][1]+=0. if k is None else float(k.detach())
                    assert torch.isfinite(loss).item();lv=float(loss.detach());loss.backward()
                    assert all(v.grad is not None and torch.isfinite(v.grad).all().item() for v in params.values())
                    gn=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(gn) and gn>0
                    lr=p["lr"]*(step/2 if step<=2 else .1+.9*.5*(1+math.cos(math.pi*(step-2)/10)))
                    for g in opt.param_groups:g["lr"]=lr
                    opt.step();torch.cuda.synchronize();check_frozen()
                    emit(dict(arm=arm,step=step,ids=ids,loss=lv,lr=lr,grad_norm=gn,directions={d:{"ce":stats[d][0]/counts[d],"kd":None if arm=="ce" else stats[d][1]/counts[d],"tokens":counts[d]} for d in counts},**m.mem()))
                    del loss,ce,k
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
    if sys.argv[1]=="prepare":prepare()
    else:run(sys.argv[2])
