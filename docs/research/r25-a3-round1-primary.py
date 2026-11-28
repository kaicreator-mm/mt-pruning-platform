"""R25 A3.1 bounded exact primary Fit for 24 frozen novel masks."""
import argparse,importlib.util,json,os,pathlib,resource,sys,time,traceback
P=pathlib.Path;R=P.home()/".cache/mt-pruning"
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
D=P(__file__).resolve().parent
base=module("r25_a1_runtime",D/"r25-a1-novel-primary.py");builder=module("r25_a3_plan",D/"r25-a3-round1-plan.py")
TEACHER=base.TEACHER
def identity():
    root=D.parent.parent;import subprocess
    run=lambda a:subprocess.run(a,check=True,capture_output=True,text=True).stdout.strip()
    head=run(["git","-C",str(root),"rev-parse","HEAD"]);tree=run(["git","-C",str(root),"rev-parse","HEAD^{tree}"]);need(not run(["git","-C",str(root),"status","--porcelain"]),"dirty A3 worktree")
    return dict(head=head,tree=tree,source_sha256=base.sha(P(__file__).read_bytes()),a1_runtime_sha256=base.sha((D/"r25-a1-novel-primary.py").read_bytes()),plan_generator_sha256={str(r):base.sha((D/f"r25-a3-round{r}-plan.py").read_bytes()) for r in (1,2,3) if (D/f"r25-a3-round{r}-plan.py").exists()})
def need(x,m):
    if not x:raise ValueError(m)
def source_plan(path):
    raw=path.read_bytes();plan=json.loads(raw);rnd=plan["round"];need(rnd in (1,2,3),"A3 round");generator=module(f"r25_a3_round{rnd}_plan",D/f"r25-a3-round{rnd}-plan.py");need(plan==generator.build_plan(),"frozen A3 plan mismatch");need(len(plan["candidates"])==24 and len({c["mask_sha256"] for c in plan["candidates"]})==24 and plan["wave_sizes"]==[24],"A3 budget")
    return plan,base.sha(raw)
def prepare(root,drv,ident,plan,ph):
    tag=f"R25_A3_ROUND{plan['round']}"
    ph=base.publish(root/"run-plan.json",plan);fp=base.fingerprint();model=drv.checkpoint_identity(drv.SOURCE,cache_dir=None,fresh=True,exact_inventory=True);need(model["teacher"]==TEACHER and model["num_experts"]==128,"teacher");need(fp==base.fingerprint(),"checkpoint changed")
    a0=base.a0_inventory(ident,drv,model,fp);a0h=base.publish(root/"a0-inventory.json",a0)
    ad=dict(status=tag+"_PRIMARY_BATCH_ADMITTED",round=plan["round"],run_plan_sha256=ph,a0_inventory_sha256=a0h,research=ident,parent_a1_report_sha256=plan["parent_a1_report_sha256"],parent_a1_independent_replay_sha256=plan["parent_a1_independent_replay_sha256"],teacher=TEACHER,candidates={c["name"]:c["mask_sha256"] for c in plan["candidates"]},ids=[r["id"] for r in plan["rows"]],indices=plan["indices"],waves=[24],holdout_fresh="FORBIDDEN",gpu_rank_admission=False,lock_order=["pipeline.lock","batch.lock"])
    ah=base.publish(root/"admission.json",ad);pm=dict(status=tag+"_PREPARED",run_plan_sha256=ph,a0_inventory_sha256=a0h,admission_sha256=ah,research=ident,checkpoint_fingerprint=fp);base.publish(root/"prepare-manifest.json",pm);return ad,ah
def resumed(root,drv,ident,plan,ph):
    pm=json.loads((root/"prepare-manifest.json").read_bytes());need(pm["research"]==ident,"resume code")
    saved=json.loads(base.pin(root/"run-plan.json",pm["run_plan_sha256"]));ad=json.loads(base.pin(root/"admission.json",pm["admission_sha256"]));json.loads(base.pin(root/"a0-inventory.json",pm["a0_inventory_sha256"]))
    need(saved==plan and pm["run_plan_sha256"]==ph and ad["research"]==ident and ad["run_plan_sha256"]==ph,"resume plan/admission");need(pm["checkpoint_fingerprint"]==base.fingerprint(),"checkpoint fingerprint");need(not drv.preflight()["blockers"],"resources")
    return ad,pm["admission_sha256"]
def execute(root,resume,plan_path):
    locks=base.acquire_locks()
    try:
        ident=identity();drv,c,prop=base.helpers();need(c.torch.__version__=="2.10.0+cpu" and __import__("transformers").__version__=="5.24.1","runtime");plan,ph=source_plan(plan_path);rnd=plan["round"];tag=f"R25_A3_ROUND{rnd}"
        if resume:
            need(root.is_dir(),"resume root")
            if (root/"prepare-manifest.json").exists():ad,ah=resumed(root,drv,ident,plan,ph)
            else:
                for name in ("run-plan.json","a0-inventory.json","admission.json"):
                    if (root/name).exists():base.quarantine(root,root/name,"incomplete prepare")
                ad,ah=prepare(root,drv,ident,plan,ph)
        else:
            need(not root.exists(),"run root exists");root.mkdir(mode=0o700,parents=True);base.event(root,tag+"_START",research=ident,plan_sha256=ph);ad,ah=prepare(root,drv,ident,plan,ph)
        selected,ctx,old=base.historical_inputs();need([(i,r) for i,r in selected]==[(i,r) for i,r in zip(plan["indices"],plan["rows"])],"rows")
        base.event(root,tag+"_ADMITTED",admission_sha256=ah,candidates=24,trajectories=240,resumed=resume)
        c.torch.set_num_threads(8);c.torch.set_num_interop_threads(1);e=c.engine_module.Engine(c.engine_module.Checkpoint(drv.SOURCE),threads=8)
        bm={int(l):v for l,v in json.loads(base.pinblob(base.SCREEN/"original.json",base.PINS["original.json"]))["candidates"]["96"]["kept"].items()};masks={z["name"]:{int(l):v for l,v in z["kept"].items()} for z in plan["candidates"]}
        manifest=[];prior={}
        if (root/"receipt-manifest.json").exists():
            for q in json.loads((root/"receipt-manifest.json").read_bytes())["receipts"]:
                key=(q["candidate"],q["index"]);need(key not in prior,"duplicate manifest");prior[key]=q["sha256"]
        started=time.monotonic();base.event(root,tag+"_TEACHER_READY",teacher=TEACHER)
        for index,r in selected:
            entries=[]
            for z in plan["candidates"]:
                path=root/"wave-1"/f"{z['name']}-{index:02d}.json";path.parent.mkdir(exist_ok=True);got=base.valid_receipt(path,z,r,index,ah,old,prior.get((z["name"],index)))
                if got is not None:entries.append((z,path,got[0],got[1],True))
            if len(entries)==24:
                manifest.extend(dict(candidate=z["name"],index=index,id=r["id"],path=str(path.relative_to(root)),sha256=h) for z,path,x,h,reused in entries);base.event(root,tag+"_ROW_REUSED",index=index);continue
            need(not drv.run(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"]),"GPU busy")
            prompt=ctx[r["id"]]["prompt_ids"];prefix=r["teacher_prefix_tokens"];t=prop.observe(c,e,prompt,prefix);a=prop.observe(c,e,prompt,prefix,bm);bc=prop.compare(t,a);del a;need(bc==old[r["id"]]["original96"],"historical Original96")
            completed=[]
            for z in plan["candidates"]:
                path=root/"wave-1"/f"{z['name']}-{index:02d}.json";cached=next((q for q in entries if q[0] is z),None)
                if cached is not None:completed.append(cached);continue
                before=time.monotonic();b=prop.observe(c,e,prompt,prefix,masks[z["name"]]);v=prop.compare(t,b);del b
                x=dict(status="PROPAGATED_FIXED_TRAJECTORY_DIAGNOSTIC_NOT_QUALITY",teacher_restored=True,original96=bc,candidate96=v,scope="common fixed input sequence; actual propagated states, not free-running translation; selected prefill rows plus every decode step",id=r["id"],line=r["line"],direction=r["direction"],consumed_prefix=prefix,index=index,teacher=TEACHER,mask_sha256=z["mask_sha256"],admission_sha256=ah,research_head=ident["head"],elapsed_seconds=time.monotonic()-before,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                base.checked(x,r,index,ah,z["mask_sha256"]);h=base.publish(path,x);completed.append((z,path,x,h,False));base.event(root,tag+"_RECEIPT",candidate=z["name"],index=index,sha256=h)
            z=prop.observe(c,e,prompt,prefix);need(prop.loghash(t)==prop.loghash(z),"teacher restoration");del t,z
            for q in completed:manifest.append(dict(candidate=q[0]["name"],index=index,id=r["id"],path=str(q[1].relative_to(root)),sha256=q[3]))
            base.publish(root/"receipt-manifest.json",dict(status=tag+"_RECEIPT_PROGRESS",receipts=manifest),replace=True);base.event(root,tag+"_ROW_COMPLETE",index=index,receipts=len(completed),elapsed_total_seconds=time.monotonic()-started)
        need(len(manifest)==240 and len({(q["candidate"],q["index"]) for q in manifest})==240,"240 receipts");base.publish(root/"receipt-manifest.json",dict(status=tag+"_RECEIPTS_COMPLETE",receipts=manifest),replace=True)
        groups={};viol={};gaps={};eligible=[]
        for z in plan["candidates"]:
            rs=[]
            for index,r in selected:
                q=next(q for q in manifest if q["candidate"]==z["name"] and q["index"]==index);x=json.loads(base.pin(root/q["path"],q["sha256"]));base.checked(x,r,index,ah,z["mask_sha256"]);rs.append(x)
            groups[z["name"]],viol[z["name"]],gaps[z["name"]]=base.aggregate(rs)
            if not viol[z["name"]]:eligible.append(z["name"])
        next_node=(f"A2.{rnd}_AFTER_INDEPENDENT_SCRIPT_REPLAY" if eligible else (f"A3.{rnd+1}_AFTER_INDEPENDENT_SCRIPT_REPLAY" if rnd<3 else "A3_BUDGET_EXHAUSTED_AFTER_INDEPENDENT_SCRIPT_REPLAY"))
        eligible.sort();out=dict(status=tag+"_PRIMARY_COMPLETE_NOT_TRANSLATION_QUALITY",round=rnd,admission_sha256=ah,run_plan_sha256=ph,completed_candidates=24,completed_candidate_trajectories=240,completed_control_teacher_trajectories=10,completed_control_original96_trajectories=10,groups=groups,violations=viol,gaps=gaps,primary_gate_pass=eligible,pareto_frontier=base.frontier(groups),next_node=next_node,a2_admission="PENDING_INDEPENDENT_SCRIPT_REPLAY",elapsed_total_seconds=time.monotonic()-started,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,limits=f"Bounded A3.{rnd} exact CPU fixed-prefix Fit only; 24 new unique masks; no GPU rank rejection, Holdout/Fresh, free-running translation or physical build.")
        h=base.publish(root/"report.json",out,replace=True);base.event(root,out["status"],report_sha256=h,primary_gate_pass=eligible,next_node=out["next_node"])
    finally:
        for f in locks:f.close()
def selftest():
    base.selftest()
    for rnd in (1,2,3):
        path=D/f"r25-a3-round{rnd}-plan.py"
        if path.exists():
            p=module(f"r25_a3_selftest_round{rnd}",path).build_plan();need(len(p["candidates"])==24 and len({c["mask_sha256"] for c in p["candidates"]})==24,f"A3 round {rnd} plan selftest")
    print(json.dumps(dict(status="PASS_R25_A3_PLAN_AND_RUNTIME_SELFTEST",candidates_per_round=24,real_model="NOT_RUN")))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--selftest",action="store_true");ap.add_argument("--execute",action="store_true");ap.add_argument("--resume",action="store_true");ap.add_argument("--root",type=P,default=R/"r25-a3-round1-primary-v1");ap.add_argument("--plan",type=P,default=D/"r25-a3-round1-plan.json");q=ap.parse_args();need(sum(bool(x) for x in (q.selftest,q.execute,q.resume))==1,"mode")
    if q.selftest:selftest();return
    tag=f"R25_A3_ROUND{json.loads(q.plan.read_bytes())['round']}"
    root=q.root;rc=0
    try:execute(root,q.resume,q.plan)
    except Exception as e:
        rc=1;traceback.print_exc()
        if root.is_dir():base.event(root,tag+"_FAILED",error=type(e).__name__+": "+str(e));base.publish(root/"terminal.json",dict(status=tag+"_FAILED",error=type(e).__name__+": "+str(e)),replace=True)
    if root.is_dir():
        base.atomic(root/"exit-code",str(rc)+"\n",replace=True)
        if rc==0:base.publish(root/"terminal.json",dict(status=tag+"_COMPLETE_NOT_TRANSLATION_QUALITY"),replace=True)
    raise SystemExit(rc)
if __name__=="__main__":main()
