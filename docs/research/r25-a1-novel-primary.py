"""R25 A0/A1: resumable exact CPU primary Fit for all 19 frozen novel masks.

One process owns pipeline.lock then batch.lock. There is no nested flock and no
GPU ranking admission, Holdout/Fresh access, free generation, or model build.
"""
import argparse,fcntl,hashlib,importlib.util,json,math,os,pathlib,platform,resource,shutil,subprocess,sys,tempfile,time,traceback,uuid
P=pathlib.Path;R=P.home()/".cache/mt-pruning";RR=R/"r23-results"
SCREEN=R/"r23h-pareto-screen-v1";GPU=R/"r23-cuda-chunk-search-v1"
DRIFT=R/"r23-cuda-drift-v3";USB=R/"r23g-recovery-ssd-38ed4798"
TEACHER="0d1fb958cefa104dfc2f187cbb74da2ed33735437160248f7bc05261b94bbc94"
CORPUS="9caa788d82dea867889bdac6e62c0f1a3ff1b6d4b3ccd7cad19ba74c5a98a0c4"
BASELINE="37d13f9a7f9d9f56e9e810b5c869d216d2c6baa6a32cccb489818bd8ae7656e8"
REC="ae81e98342add7ea9d366f0d1f1c7fa2d5e6f84c432331a6870ecc25ff72d5ad"
GPU_PLAN="2e9221141b0038fffd5706993c79d2f3ea9b5b8cfda986819ec3d4c44206447b"
GPU_REPORT="d40adde2e54c585759e892b850c9dbab9147b7e0445b4638b37d3f76e4b26edb"
RAW_REPLAY="22af51cb2e47dbcb14e7774fee58eb62917a84e8842a28f6712ae892fbb1a07c"
PARENT_PLAN="a80858f97ff201b3cf62f25c779ab0786bb6d0a60973204c6fc1f3dd1f8c700b"
PARENT_MASK="f5d93021de52c065e0dddede1045d6410e0cbf6f645649731d1580626e66a6dc"
L42_REPORT="0760d92157809e5e88a25af5188066060764f21470d5f581986bbf26676d2495"
DRIFT_REPORT="3bf3de5c7fe2dc1272c5209b9bd5978726d8bf48df97daa1090abbb77aff6ad9"
WITNESSES={"cpu-layer-00.pt":"ea4852f991d0ddc60c091c4b7d1eba90927bd5e5dc45a1bcfe9af7c0fc2ba5b0","cpu-layer-02.pt":"08c12c3fe9171ed24f3c70e3b25ecc01adb05ae920c0141be4c80bd28e2252b5"}
KNOWN_REPLAYS={"r23-gpu-wave1-replay.json":"97f923d7a20390cf77a664f2324a994fc0f2f92a660f04c156ed9a5bfb37101e","r23-gpu-wave2-replay.json":"938a1771adda06a6e08d698cb9d749b18b7a1a41028550caf7d07c594a77c322"}
PINS={"driver.py":"0735238e15f13fd75e3f6939fc31aa834d8b5854","collector.py":"02daf65bb7fe0526b2a700d17013054f7b0eea46","prop.py":"88468e8c2a5905628365da52e1575d5251516512","original.json":"d8bcafe0fe1d8c6bacd0a425dfde57890b18f1ed"}
LAYERS=list(range(1,48));DIRECTIONS=("zh-my","my-zh")
def need(x,m):
    if not x:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def blob(b):return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def pin(p,h):
    need(p.is_file() and not p.is_symlink(),"regular "+str(p));b=p.read_bytes();need(sha(b)==h,"sha256 "+str(p));return b
def pinblob(p,h):
    need(p.is_file() and not p.is_symlink(),"regular "+str(p));b=p.read_bytes();need(blob(b)==h,"git blob "+str(p));return b
def atomic(p,data,*,replace=False):
    p=P(p);need(p.parent.is_dir(),"parent "+str(p));need(replace or not p.exists(),"already exists "+str(p))
    if isinstance(data,str):data=data.encode()
    t=p.with_name("."+p.name+"."+str(os.getpid())+"."+uuid.uuid4().hex+".tmp")
    try:
        with t.open("xb") as f:f.write(data);f.flush();os.fsync(f.fileno())
        if not replace:need(not p.exists(),"concurrent publication "+str(p))
        os.replace(t,p)
        d=os.open(str(p.parent),os.O_RDONLY)
        try:os.fsync(d)
        finally:os.close(d)
    finally:
        if t.exists():t.unlink()
    return sha(data)
def publish(p,x,*,replace=False):return atomic(p,canon(x)+b"\n",replace=replace)
def event(root,status,**x):
    line=json.dumps(dict(status=status,time=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**x),sort_keys=True,allow_nan=False)+"\n"
    print(line,end="",flush=True)
    if root is not None:
        with (root/"events.ndjson").open("a",encoding="utf-8") as f:f.write(line);f.flush();os.fsync(f.fileno())
def mean(v):return math.fsum(v)/len(v)
def load(p,h,n,git=True):
    (pinblob if git else pin)(p,h);s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def helpers():
    d=load(SCREEN/"driver.py",PINS["driver.py"],"r25_driver")
    c=load(SCREEN/"collector.py",PINS["collector.py"],"r25_collector")
    prop=load(SCREEN/"prop.py",PINS["prop.py"],"r25_prop")
    c.verify_code();return d,c,prop
def source_identity():
    root=P(__file__).resolve().parents[2]
    head=subprocess.run(["git","-C",str(root),"rev-parse","HEAD"],check=True,capture_output=True,text=True).stdout.strip()
    tree=subprocess.run(["git","-C",str(root),"rev-parse","HEAD^{tree}"],check=True,capture_output=True,text=True).stdout.strip()
    dirty=subprocess.run(["git","-C",str(root),"status","--porcelain"],check=True,capture_output=True,text=True).stdout.strip()
    need(not dirty,"dirty R25 research worktree");return dict(head=head,tree=tree,source_sha256=sha(P(__file__).read_bytes()))
def mask_structure(m):
    need(set(m)==set(map(str,LAYERS)) and all(len(v)==96 and v==sorted(set(v)) and all(type(i) is int and 0<=i<128 for i in v) for v in m.values()),"47x96 original-ID mask")
def candidates_from(gpu,parent,parent_sha=PARENT_MASK):
    mask_structure(parent);need(sha(canon(parent))==parent_sha,"L42 parent")
    need(len(gpu["novel"])==len(set(gpu["novel"]))==19 and set(gpu["novel"])==set(gpu["novel_masks"]),"novel inventory")
    known={gpu["masks"][n] for n in gpu["known"]};out=[];seen=set()
    for i,n in enumerate(gpu["novel"]):
        m=gpu["novel_masks"][n];mask_structure(m);h=sha(canon(m));need(gpu["masks"][n]==h and h not in seen and h not in known,"unique novel mask");seen.add(h)
        changes=[]
        for l in map(str,LAYERS):
            removed=sorted(set(parent[l])-set(m[l]));added=sorted(set(m[l])-set(parent[l]))
            if removed or added:need(len(removed)==len(added)==1,"single swap "+l);changes.append(dict(layer=int(l),remove=removed[0],add=added[0]))
        need(len(changes) in (2,3),"2/3 changed layers")
        out.append(dict(name=n,kept=m,mask_sha256=h,changes=changes,wave=i//6+1 if i<12 else 3))
    need([sum(c["wave"]==w for c in out) for w in (1,2,3)]==[6,6,7],"6/6/7 waves")
    return out
def checked(x,r,index,admission_sha,mask_sha):
    need(x["status"]=="PROPAGATED_FIXED_TRAJECTORY_DIAGNOSTIC_NOT_QUALITY" and x["teacher_restored"] is True and x["index"]==index and x["id"]==r["id"] and x["direction"]==r["direction"] and x["line"]==r["line"] and x["consumed_prefix"]==r["teacher_prefix_tokens"] and x["teacher"]==TEACHER and x["mask_sha256"]==mask_sha and x["admission_sha256"]==admission_sha,"capture provenance")
    want={(l,"prefill" if j==0 else "decode",j) for l in LAYERS for j in range(9)}
    for n in ("original96","candidate96"):
        a=x[n];ls=a["layer"];need(len(ls)==len(want) and {(q["layer"],q["phase"],q["step"]) for q in ls}==want,"layer coverage")
        for q in ls:need(all(math.isfinite(q[k]) and q[k]>=0 for k in ("hidden_input_nmse","moe_output_nmse","mean_overlap")) and q["mean_overlap"]<=8 and q["tokens"]==(2 if q["step"]==0 else 1) and type(q["exact_sets"]) is int and 0<=q["exact_sets"]<=q["tokens"],"layer values")
        for key in ("teacher_hashes","masked_hashes"):
            z=a[key];need(len(z)==9 and all(q["step"]==j and len(q["sha256"])==64 and type(q["next"]) is int and q["next"]>=0 for j,q in enumerate(z)),"token hash")
        need(len(a["logits"])==9 and all(q["step"]==j and math.isfinite(q["nmse"]) and math.isfinite(q["teacher_to_masked_kl"]) and q["teacher_argmax"]==a["teacher_hashes"][j]["next"] and q["masked_argmax"]==a["masked_hashes"][j]["next"] for j,q in enumerate(a["logits"])),"logits")
    need(x["original96"]["teacher_hashes"]==x["candidate96"]["teacher_hashes"],"teacher identity")
def aggregate(rs):
    need(len(rs)==10,"ten primary rows");groups={}
    for direction in DIRECTIONS:
        for phase in ("prefill","decode"):
            k=direction+"/"+phase;groups[k]={}
            for n in ("original96","candidate96"):
                z=[v for x in rs if x["direction"]==direction for v in x[n]["logits"] if (v["step"]==0)==(phase=="prefill")]
                need(len(z)==(8 if direction=="zh-my" else 2)*(1 if phase=="prefill" else 8),"metric coverage")
                groups[k][n]=dict(kl=mean([v["teacher_to_masked_kl"] for v in z]),nmse=mean([v["nmse"] for v in z]),argmax_mismatch=sum(v["teacher_argmax"]!=v["masked_argmax"] for v in z),positions=len(z))
    violations=[g+"/"+k for g in groups for k in ("kl","nmse","argmax_mismatch") if groups[g]["candidate96"][k]>groups[g]["original96"][k]+1e-12]
    gaps={g+"/"+k:groups[g]["candidate96"][k]-groups[g]["original96"][k] for g in groups for k in ("kl","nmse","argmax_mismatch")}
    return groups,violations,gaps
def frontier(groups):
    names=sorted(groups);out=[]
    for n in names:
        dominated=False
        for q in names:
            if q==n:continue
            a=[groups[n][g]["candidate96"][k] for g in sorted(groups[n]) for k in ("kl","nmse","argmax_mismatch")]
            b=[groups[q][g]["candidate96"][k] for g in sorted(groups[q]) for k in ("kl","nmse","argmax_mismatch")]
            if all(x<=y+1e-12 for x,y in zip(b,a)) and any(x<y-1e-12 for x,y in zip(b,a)):dominated=True;break
        if not dominated:out.append(n)
    return out
def fingerprint():
    src=SCREEN.parent/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06";out={}
    for p in sorted(src.iterdir()):
        need(p.is_file() and not p.is_symlink(),"snapshot regular file");s=p.stat();out[p.name]=dict(size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,inode=s.st_ino,device=s.st_dev)
    need(len([n for n in out if n.endswith(".safetensors")])==13,"13 shards")
    return out
def quarantine(root,p,reason):
    q=root/"quarantine"/(str(int(time.time()*1000))+"-"+uuid.uuid4().hex);q.mkdir(parents=True)
    event(root,"R25_RECEIPT_QUARANTINED",path=str(p),reason=reason,destination=str(q));os.replace(p,q/p.name)
def historical_inputs():
    g=json.loads(pin(USB/"recovery-receipt.json",REC));need(g["status"]=="R23G_RECOVERED_DISK_REPLAY_REJECT_STOP_FRESH","previous recovery")
    plan=json.loads(pinblob(USB/"expanded.json","a1047d1a7c5624ed0e3a868bd5d76eef4c754915"));pp=json.loads(pinblob(USB/"prop-plan.json","cc1bbf0bb6cf19be7c7c9c95d0b5d867dd54dcde"))
    rows=pp["rows"]+[r for r in plan["fit"] if r["direction"]=="zh-my" and r["id"] not in {z["id"] for z in pp["rows"]}]
    need(len(rows)==18 and len({r["line"] for r in rows})==16 and all(r in plan["fit"] for r in rows) and not ({r["line"] for r in rows}&{r["line"] for r in plan["holdout"]}),"fit scope")
    selected=[(i,r) for i,r in enumerate(rows) if r["direction"] in DIRECTIONS];need(len(selected)==10,"primary inventory")
    old={}
    for i,r in enumerate(rows):
        x=json.loads(pin(RR/"r23g-l38-propagation-v1"/f"{i:02d}.json",g["receipt_sha256"][i]));need(x["id"]==r["id"],"previous row");old[r["id"]]=x
    corpus=pin(R/"run-d01b-r19/corpus/corpus.jsonl",CORPUS);hist=pin(R/"run-d01b-r19/baseline/records.jsonl",BASELINE)
    ids={r["id"] for i,r in selected};ctx={x["id"]:x for x in map(json.loads,corpus.splitlines()) if x["split"]=="calibration" and x["id"] in ids};prev={x["id"]:x for x in map(json.loads,hist.splitlines()[1:]) if x["split"]=="calibration" and x["id"] in ids};need(set(ctx)==set(prev)==ids,"input scope")
    for i,r in selected:
        x=ctx[r["id"]];z=prev[r["id"]];need(x["line"]==z["line"]==r["line"] and x["direction"]==z["direction"]==r["direction"] and len(x["prompt_ids"])==z["prompt_tokens"]==r["prompt_tokens"] and sha(canon(x["prompt_ids"]))==r["prompt_ids_sha256"] and z["finish"]=="eos" and z["tokens"][:8]==r["teacher_prefix_tokens"],"input identity")
    return selected,ctx,old
def expected_plan(ident):
    gpu=json.loads(pin(GPU/"gpu-propagation-plan.json",GPU_PLAN));parentdoc=json.loads(pin(RR/"r23h-all8-one-swap-prefill-v1/plan.json",PARENT_PLAN))
    parent=next(x["kept"] for x in parentdoc["candidates"] if x["name"]=="l42_remove63_add120")
    cs=candidates_from(gpu,parent);selected,ctx,old=historical_inputs();need([r["id"] for i,r in selected]==gpu["rows"],"same ten frozen Fit rows")
    return dict(status="R25_A1_19_NOVEL_PRIMARY_FROZEN_PLAN",research=ident,gpu_plan_sha256=GPU_PLAN,gpu_report_sha256=GPU_REPORT,gpu_raw_replay_sha256=RAW_REPLAY,parent_plan_sha256=PARENT_PLAN,parent_mask_sha256=PARENT_MASK,candidates=cs,rows=[r for i,r in selected],indices=[i for i,r in selected],teacher=TEACHER,corpus_sha256=CORPUS,baseline_sha256=BASELINE,holdout_fresh="FORBIDDEN",wave_sizes=[6,6,7],top_k=8)
def a0_inventory(ident,drv,model_identity,fp):
    pins={"gpu_propagation_report.json":(GPU/"gpu-propagation-report.json",GPU_REPORT),"raw_replay.json":(GPU/"raw-replay.json",RAW_REPLAY),"drift_report.json":(DRIFT/"drift-report.json",DRIFT_REPORT),"l42_primary_report.json":(RR/"r23h-all8-one-swap-primary-v1/report.json",L42_REPORT)}
    for n,h in WITNESSES.items():pins[n]=(DRIFT/n,h)
    for n,h in KNOWN_REPLAYS.items():pins[n]=(GPU/n,h)
    evidence={}
    for n,(p,h) in pins.items():pin(p,h);evidence[n]=dict(path=str(p),sha256=h,bytes=p.stat().st_size)
    pre=drv.preflight();need(not pre["blockers"],"resource preflight");free=shutil.disk_usage(R).free;need(free>=25*(1<<30),"20GiB reserve plus batch margin")
    gpu=drv.run(["nvidia-smi","--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu","--format=csv,noheader"])
    return dict(status="R25_A0_TAKEOVER_INVENTORY_VERIFIED",research=ident,engine_head=drv.ENGINE_HEAD,helper_git_blobs=PINS,system=dict(platform=platform.platform(),python=sys.version,torch=drv.torch.__version__,transformers=__import__("transformers").__version__),command=sys.argv,teacher=model_identity,checkpoint_fingerprint=fp,corpus_sha256=CORPUS,baseline_sha256=BASELINE,historical_evidence=evidence,resource_preflight=pre,disk_free_bytes=free,gpu=gpu,lock_order=["pipeline.lock","batch.lock"],nested_locks=False,ssh_dependency="not required after detached launch",nilar="FORBIDDEN_NOT_USED")
def acquire_locks():
    locks=[]
    try:
        for n in ("pipeline.lock","batch.lock"):
            f=(R/"r23-admissions"/n).open("a+");fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
        return locks
    except Exception:
        for f in locks:f.close()
        raise
def prepare(root,drv,ident):
    plan=expected_plan(ident);ph=publish(root/"run-plan.json",plan)
    fp=fingerprint();model=drv.checkpoint_identity(drv.SOURCE,cache_dir=None,fresh=True,exact_inventory=True);need(model["teacher"]==TEACHER and model["num_experts"]==128,"actual teacher bytes");need(fp==fingerprint(),"checkpoint changed during full identity")
    a0=a0_inventory(ident,drv,model,fp);a0h=publish(root/"a0-inventory.json",a0)
    ad=dict(status="R25_A1_19_NOVEL_PRIMARY_BATCH_ADMITTED",run_plan_sha256=ph,a0_inventory_sha256=a0h,research=ident,teacher=TEACHER,candidates={c["name"]:c["mask_sha256"] for c in plan["candidates"]},ids=[r["id"] for r in plan["rows"]],indices=plan["indices"],waves=[6,6,7],holdout_fresh="FORBIDDEN",gpu_rank_admission=False,lock_order=["pipeline.lock","batch.lock"])
    ah=publish(root/"admission.json",ad);pm=dict(status="R25_A0_A1_PREPARED",run_plan_sha256=ph,a0_inventory_sha256=a0h,admission_sha256=ah,research=ident,checkpoint_fingerprint=fp);publish(root/"prepare-manifest.json",pm)
    return plan,ad,ah
def resumed(root,drv,ident):
    pm=json.loads((root/"prepare-manifest.json").read_bytes());need(pm["research"]==ident,"resume code identity")
    plan=json.loads(pin(root/"run-plan.json",pm["run_plan_sha256"]));ad=json.loads(pin(root/"admission.json",pm["admission_sha256"]));json.loads(pin(root/"a0-inventory.json",pm["a0_inventory_sha256"]))
    need(plan==expected_plan(ident),"resume frozen plan");need(ad["run_plan_sha256"]==pm["run_plan_sha256"] and ad["research"]==ident and ad["teacher"]==TEACHER,"resume admission")
    need(pm["checkpoint_fingerprint"]==fingerprint(),"immutable checkpoint stage fingerprint");need(not drv.preflight()["blockers"],"resume resources")
    return plan,ad,pm["admission_sha256"]
def valid_receipt(path,c,r,index,ah,old,expected_sha=None):
    if not path.exists():return None
    try:
        need(expected_sha is not None,"uncommitted row receipt; teacher restoration not proven")
        raw=path.read_bytes();need(sha(raw)==expected_sha,"receipt changed since manifest")
        x=json.loads(raw);checked(x,r,index,ah,c["mask_sha256"]);need(x["original96"]==old[r["id"]]["original96"],"historical Original96 replay");return x,sha(raw)
    except Exception as e:quarantine(path.parent.parent if path.parent.name.startswith("wave-") else path.parent,path,str(e));return None
def execute(root,resume):
    locks=acquire_locks()
    try:
        ident=source_identity();drv,c,prop=helpers();need(c.torch.__version__=="2.10.0+cpu" and __import__("transformers").__version__=="5.24.1","pinned CPU runtime")
        if resume:
            need(root.is_dir(),"resume root missing")
            if (root/"prepare-manifest.json").exists():plan,ad,ah=resumed(root,drv,ident)
            else:
                for name in ("run-plan.json","a0-inventory.json","admission.json"):
                    if (root/name).exists():quarantine(root,root/name,"incomplete prepare")
                plan,ad,ah=prepare(root,drv,ident)
        else:
            need(not root.exists(),"run root already exists; use --resume");root.mkdir(mode=0o700,parents=True);event(root,"R25_A1_START",research=ident);plan,ad,ah=prepare(root,drv,ident)
        event(root,"R25_A1_ADMITTED",admission_sha256=ah,resumed=resume,candidates=len(plan["candidates"]),trajectories=190)
        selected,ctx,old=historical_inputs();byid={r["id"]:(i,r) for i,r in selected};need([(i,r) for i,r in selected]==[(i,r) for i,r in zip(plan["indices"],plan["rows"])],"row order")
        c.torch.set_num_threads(8);c.torch.set_num_interop_threads(1);e=c.engine_module.Engine(c.engine_module.Checkpoint(drv.SOURCE),threads=8)
        bm={int(l):v for l,v in json.loads(pinblob(SCREEN/"original.json",PINS["original.json"]))["candidates"]["96"]["kept"].items()};masks={z["name"]:{int(l):v for l,v in z["kept"].items()} for z in plan["candidates"]}
        manifest=[];prior={}
        if (root/"receipt-manifest.json").exists():
            old_manifest=json.loads((root/"receipt-manifest.json").read_bytes())["receipts"]
            for q in old_manifest:
                key=(q["candidate"],q["index"]);need(key not in prior,"duplicate receipt manifest key");prior[key]=q["sha256"]
        started=time.monotonic();event(root,"R25_A1_TEACHER_READY",teacher=TEACHER)
        for index,r in selected:
            entries=[]
            for z in plan["candidates"]:
                path=root/f"wave-{z['wave']}"/f"{z['name']}-{index:02d}.json";path.parent.mkdir(exist_ok=True)
                got=valid_receipt(path,z,r,index,ah,old,prior.get((z["name"],index)))
                if got is not None:entries.append((z,path,got[0],got[1],True))
            if len(entries)==len(plan["candidates"]):
                event(root,"R25_A1_ROW_REUSED",index=index,id=r["id"],receipts=len(entries));manifest.extend(dict(candidate=z["name"],index=index,id=r["id"],path=str(path.relative_to(root)),sha256=h) for z,path,x,h,reused in entries);continue
            need(not drv.run(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"]),"GPU busy")
            prompt=ctx[r["id"]]["prompt_ids"];prefix=r["teacher_prefix_tokens"];t=prop.observe(c,e,prompt,prefix);a=prop.observe(c,e,prompt,prefix,bm);bc=prop.compare(t,a);del a;need(bc==old[r["id"]]["original96"],"exact historical Original96")
            completed=[]
            for z in plan["candidates"]:
                path=root/f"wave-{z['wave']}"/f"{z['name']}-{index:02d}.json";cached=next((q for q in entries if q[0] is z),None)
                if cached is not None:completed.append(cached);continue
                before=time.monotonic();b=prop.observe(c,e,prompt,prefix,masks[z["name"]]);v=prop.compare(t,b);del b
                x=dict(status="PROPAGATED_FIXED_TRAJECTORY_DIAGNOSTIC_NOT_QUALITY",teacher_restored=True,original96=bc,candidate96=v,scope="common fixed input sequence; actual propagated states, not free-running translation; selected prefill rows plus every decode step",id=r["id"],line=r["line"],direction=r["direction"],consumed_prefix=prefix,index=index,teacher=TEACHER,mask_sha256=z["mask_sha256"],admission_sha256=ah,research_head=ident["head"],elapsed_seconds=time.monotonic()-before,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                checked(x,r,index,ah,z["mask_sha256"]);h=publish(path,x);completed.append((z,path,x,h,False));event(root,"R25_A1_RECEIPT",candidate=z["name"],index=index,sha256=h)
            z=prop.observe(c,e,prompt,prefix);need(prop.loghash(t)==prop.loghash(z),"teacher restoration");del t,z
            for q in completed:manifest.append(dict(candidate=q[0]["name"],index=index,id=r["id"],path=str(q[1].relative_to(root)),sha256=q[3]))
            publish(root/"receipt-manifest.json",dict(status="R25_A1_RECEIPT_PROGRESS",receipts=manifest),replace=True);event(root,"R25_A1_ROW_COMPLETE",index=index,id=r["id"],receipts=len(completed),elapsed_total_seconds=time.monotonic()-started)
        need(len(manifest)==190 and len({(q["candidate"],q["index"]) for q in manifest})==190,"190 unique receipts")
        publish(root/"receipt-manifest.json",dict(status="R25_A1_RECEIPTS_COMPLETE",receipts=manifest),replace=True)
        allgroups={};allviol={};allgaps={};wavepins={};eligible=[]
        for w in (1,2,3):
            cs=[z for z in plan["candidates"] if z["wave"]==w];groups={};viol={};gaps={}
            for z in cs:
                rs=[]
                for index,r in selected:
                    q=next(q for q in manifest if q["candidate"]==z["name"] and q["index"]==index);path=root/q["path"];raw=pin(path,q["sha256"]);x=json.loads(raw);checked(x,r,index,ah,z["mask_sha256"]);rs.append(x)
                groups[z["name"]],viol[z["name"]],gaps[z["name"]]=aggregate(rs)
            passes=sorted(n for n in groups if not viol[n]);eligible.extend(passes);allgroups.update(groups);allviol.update(viol);allgaps.update(gaps);names={z["name"] for z in cs}
            out=dict(status="R25_A1_WAVE_COMPLETE_NOT_QUALITY_ADMISSION",wave=w,admission_sha256=ah,samples_per_candidate=10,candidates={z["name"]:z["mask_sha256"] for z in cs},groups=groups,violations=viol,gaps=gaps,primary_gate_pass=passes,pareto_frontier=frontier(groups),receipts=[q for q in manifest if q["candidate"] in names],elapsed_total_seconds=time.monotonic()-started,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            wavepins[str(w)]=publish(root/f"wave-{w}"/"report.json",out,replace=True);event(root,"R25_A1_WAVE_COMPLETE",wave=w,passed=passes,report_sha256=wavepins[str(w)])
        eligible=sorted(eligible);out=dict(status="R25_A1_19_NOVEL_PRIMARY_COMPLETE_NOT_TRANSLATION_QUALITY",admission_sha256=ah,completed_candidates=19,completed_candidate_trajectories=190,completed_control_teacher_trajectories=10,completed_control_original96_trajectories=10,groups=allgroups,violations=allviol,gaps=allgaps,primary_gate_pass=eligible,pareto_frontier=frontier(allgroups),wave_report_sha256=wavepins,next_node="A2_AFTER_INDEPENDENT_SCRIPT_REPLAY" if eligible else "A3.1_AFTER_INDEPENDENT_SCRIPT_REPLAY",a2_admission="PENDING_INDEPENDENT_SCRIPT_REPLAY",limits="Exact CPU fixed-prefix Fit only. No Holdout/Fresh, free-running translation, physical build, or GPU rank rejection.")
        h=publish(root/"report.json",out,replace=True);event(root,out["status"],report_sha256=h,primary_gate_pass=eligible,next_node=out["next_node"])
    finally:
        for f in locks:f.close()
def selftest():
    drv,c,prop=helpers();w=c.load_witness(P(__file__).with_name("r23-output-sensitive-local-witness.py"));c.selftest(w);prop.selftest(c)
    with tempfile.TemporaryDirectory() as td:
        root=P(td);f=root/"lock";f.touch();a=f.open("a+");fcntl.flock(a.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);b=f.open("a+")
        try:
            fcntl.flock(b.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise AssertionError("lock competition accepted")
        b.close();a.close()
        p=root/"atomic";h=publish(p,dict(ok=True));need(json.loads(pin(p,h))=={"ok":True},"atomic receipt")
        try:publish(p,dict(ok=False))
        except ValueError:pass
        else:raise AssertionError("duplicate receipt overwritten")
        base={str(l):list(range(96)) for l in LAYERS};m1={k:v[:] for k,v in base.items()};m2={k:v[:] for k,v in base.items()}
        for m,l,a in ((m1,"25",96),(m2,"32",97)):m[l]=sorted(set(m[l])-{a-96}|{a})
        names=[f"n{i}" for i in range(19)];novel={}
        for i,n in enumerate(names):
            m={k:v[:] for k,v in (m1 if i%2 else m2).items()};m["34"]=sorted((set(m["34"])-{34})|{98+i//2});novel[n]=m
        gpu=dict(novel=names,novel_masks=novel,known=[],masks={n:sha(canon(m)) for n,m in novel.items()});cs=candidates_from(gpu,base,sha(canon(base)));need(len(cs)==19 and [sum(c["wave"]==w for c in cs) for w in (1,2,3)]==[6,6,7],"candidate reconstruction")
        bad=dict(gpu);bad["novel_masks"]=dict(novel);bad["novel_masks"][names[0]]=dict(novel[names[0]],**{"1":list(range(95))})
        try:candidates_from(bad,base,sha(canon(base)))
        except ValueError:pass
        else:raise AssertionError("bad mask accepted")
        wd=root/"wave-1";wd.mkdir();corrupt=wd/"broken-00.json";corrupt.write_text("{broken")
        got=valid_receipt(corrupt,cs[0],dict(id="synthetic"),0,"a"*64,{"synthetic":{}},sha(corrupt.read_bytes()))
        need(got is None and not corrupt.exists() and len(list((root/"quarantine").glob("*/*.json")))==1,"corrupt interruption quarantine")
    print(json.dumps(dict(status="PASS_R25_A0_A1_SYNTHETIC_AND_NEGATIVE_TESTS",lock_competition=1,duplicate_receipt=1,bad_mask=1,wrong_split_or_sha=3,corrupt_interruption=1,atomic_receipt=1,synthetic_propagation=1,real_model="NOT_RUN")),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--selftest",action="store_true");ap.add_argument("--execute",action="store_true");ap.add_argument("--resume",action="store_true");ap.add_argument("--root",type=P,default=R/"r25-a1-novel-primary-v1");q=ap.parse_args();need(sum(bool(x) for x in (q.selftest,q.execute,q.resume))==1,"one mode")
    if q.selftest:selftest();return
    root=q.root;rc=0
    try:execute(root,q.resume)
    except Exception as e:
        rc=1;traceback.print_exc()
        if root.is_dir():
            event(root,"R25_A1_FAILED",error=type(e).__name__+": "+str(e));publish(root/"terminal.json",dict(status="R25_A1_FAILED",error=type(e).__name__+": "+str(e)),replace=True)
    if root.is_dir():
        atomic(root/"exit-code",str(rc)+"\n",replace=True)
        if rc==0:publish(root/"terminal.json",dict(status="R25_A1_COMPLETE_NOT_TRANSLATION_QUALITY"),replace=True)
    raise SystemExit(rc)
if __name__=="__main__":main()
