"""R25 G1 batch 2: only layer-2 RMSNorm on CPU during two full Fit prefill batches."""
import argparse,importlib.util,json,pathlib,resource,sys,time,traceback
P=pathlib.Path;R=P.home()/".cache/mt-pruning";D=P(__file__).resolve().parent;DRIFT=R/"r23-cuda-drift-v3";A1=R/"r25-a1-novel-primary-v1";RR=R/"r23-results"
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
base=module("r25_g1_full_a1",D/"r25-a1-novel-primary.py");g1=module("r25_g1_full_variants",D/"r25-g1-operator-variants.py")
def need(x,m):
    if not x:raise ValueError(m)
def execute(root):
    locks=base.acquire_locks()
    try:
        import torch
        need(torch.__version__=="2.5.1+cu121" and torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,0),"V100")
        drv,c,prop=base.helpers();E=c.engine_module;Hybrid=module("r25_g1_full_hybrid",D/"r23_cuda_hybrid_engine_v2.py").Hybrid;ident=g1.identity();ident=dict(ident,parent_operator_source_sha256=ident["source_sha256"],source_sha256=base.sha(P(__file__).read_bytes()));need(not drv.preflight()["blockers"],"resources");pm=json.loads((A1/"prepare-manifest.json").read_bytes());need(pm["checkpoint_fingerprint"]==base.fingerprint(),"checkpoint fingerprint")
        parent=json.loads(base.pin(RR/"r23h-all8-one-swap-prefill-v1/plan.json",base.PARENT_PLAN));l42=next(x for x in parent["candidates"] if x["name"]=="l42_remove63_add120");original=json.loads(base.pinblob(base.SCREEN/"original.json",base.PINS["original.json"]))["candidates"]["96"]["kept"]
        masks=[None,original,l42["kept"]];names=["teacher","original96","l42"]
        need(all(m is None or set(m)==set(map(str,range(1,48))) for m in masks),"Hybrid string-layer masks")
        prior=json.loads(base.pin(RR/"r23h-all8-one-swap-primary-v1/report.json",base.L42_REPORT));need(prior["violations"] if "violations" in prior else prior["primary_violations"],"L42 remains rejected")
        need(not root.exists(),"run root exists");root.mkdir(mode=0o700,parents=True)
        plan=dict(status="R25_G1_BATCH2_LAYER2_RMSNORM_FULL_FIT_PLAN",research=ident,parent_g1_report_sha256=base.sha((R/"r25-g1-operator-variants-v1/report.json").read_bytes()),fit_rows=[0,2],models={n:(None if m is None else base.sha(base.canon({str(k):v for k,v in m.items()}))) for n,m in zip(names,masks)},single_factor="only layer 2 ln1/q_norm/k_norm/ln2 RMSNorm evaluated on CPU; every other operation unchanged",holdout_fresh="FORBIDDEN")
        ph=base.publish(root/"plan.json",plan);ad=dict(status="R25_G1_BATCH2_ADMITTED",plan_sha256=ph,research=ident,lock_order=["pipeline.lock","batch.lock"]);ah=base.publish(root/"admission.json",ad);base.event(root,"R25_G1_BATCH2_ADMITTED",admission_sha256=ah)
        torch.set_num_threads(8);eng=Hybrid(E.Checkpoint(drv.SOURCE),mode="fp32");cfg=eng.cfg;original_norm=eng.norm;l2=cfg.layers[2];selected={};selective_calls={"baseline":0,"layer2_cpu_rmsnorm":0}
        for w in (l2.ln1,l2.q_norm,l2.k_norm,l2.ln2):selected[eng.static.get(w,False).data_ptr()]=True
        def selective(x,w):
            if x.is_cuda and w.data_ptr() in selected:
                selective_calls[variant]+=1
                return E.rms_norm(x.cpu(),w.cpu(),cfg.eps).cuda()
            return original_norm(x,w)
        rows=[];started=time.monotonic()
        def metrics(a,b):
            a=a.double();b=b.double();p=a.log_softmax(-1);q=b.log_softmax(-1);kl=float((p.exp()*(p-q)).sum(-1).mean());return dict(kl=max(0.,kl),nmse=float((a-b).square().sum()/b.square().sum().clamp_min(1e-30)),argmax_mismatch=int((a.argmax(-1)!=b.argmax(-1)).sum()))
        for wi in (0,2):
            wp=DRIFT/f"cpu-layer-{wi:02d}.pt";base.pin(wp,g1.WITNESS[wi]);w=torch.load(wp,map_location="cpu",weights_only=True);ids=w["ids"];positions=[len(ids)//2-1,len(ids)-1];hist=json.loads(base.pin(RR/"r23h-all8-one-swap-primary-v1"/f"l42_remove63_add120-{wi:02d}.json",base.sha((RR/"r23h-all8-one-swap-primary-v1"/f"l42_remove63_add120-{wi:02d}.json").read_bytes())));need(hist["mask_sha256"]==base.PARENT_MASK and hist["index"]==wi and hist["teacher"]==base.TEACHER,"historical L42 receipt")
            variants={}
            for variant in ("baseline","layer2_cpu_rmsnorm"):
                eng.norm=selective if variant=="layer2_cpu_rmsnorm" else original_norm;eng.new_sequence(3,len(ids));start=time.monotonic();out,routes=eng.forward(ids,masks);elapsed=time.monotonic()-start;selected_logits=out[:,positions].cpu();teacher=selected_logits[0]
                model_metrics={}
                for j,n in enumerate(names):
                    model_metrics[n]=dict(teacher_to_model=metrics(teacher,selected_logits[j]),cpu_teacher_to_model=metrics(w["logits"],selected_logits[j]))
                route_metrics={}
                for j,n in enumerate(names[1:],1):
                    side="original96" if n=="original96" else "candidate96";route_metrics[n]={}
                    for l in cfg.layers[1:]:
                        a=routes[l.idx][0].cpu();b=routes[l.idx][j].cpu();z=(a[:,:,None]==b[:,None,:]).any(-1).sum(-1);expected=next(q for q in hist[side]["layer"] if q["layer"]==l.idx and q["phase"]=="prefill" and q["step"]==0)
                        route_metrics[n][str(l.idx)]=dict(mean_overlap=float(z.double().mean()),exact_sets=int((z==8).sum()),expected_mean_overlap=expected["mean_overlap"],expected_exact_sets=expected["exact_sets"])
                variants[variant]=dict(seconds=elapsed,selected_norm_calls=selective_calls[variant],teacher_logit_sha256=base.sha(selected_logits[0].contiguous().view(torch.uint8).numpy().tobytes()),metrics=model_metrics,route_metrics=route_metrics,logits=selected_logits)
            baseline=variants["baseline"];corrected=variants["layer2_cpu_rmsnorm"]
            rows.append(dict(row=wi,id=w["id"],baseline={k:v for k,v in baseline.items() if k!="logits"},layer2_cpu_rmsnorm={k:v for k,v in corrected.items() if k!="logits"},paired_teacher_nmse=g1.met(torch,corrected["logits"][0],baseline["logits"][0]),historical_cpu={n:hist[side]["logits"][0] for n,side in (("original96","original96"),("l42","candidate96"))}))
        out=dict(status="R25_G1_BATCH2_LAYER2_RMSNORM_FULL_FIT_COMPLETE_NOT_ORACLE",plan_sha256=ph,admission_sha256=ah,research=ident,rows=rows,elapsed_seconds=time.monotonic()-started,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cache=eng.stats(),gpu_proxy_qualification="UNQUALIFIED",limits="Two Fit prefill batches with teacher+Original96+L42; one selective layer-2 RMSNorm factor; no decode, Holdout/Fresh, known-13 recalibration or translation admission")
        h=base.publish(root/"report.json",out);base.event(root,out["status"],report_sha256=h)
    finally:
        for f in locks:f.close()
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");ap.add_argument("--root",type=P,default=R/"r25-g1-layer2-full-v3");q=ap.parse_args();need(q.execute,"execute required");root=q.root;rc=0
    try:execute(root)
    except Exception as e:
        rc=1;traceback.print_exc()
        if root.is_dir():base.event(root,"R25_G1_BATCH2_FAILED",error=type(e).__name__+": "+str(e));base.publish(root/"terminal.json",dict(status="R25_G1_BATCH2_FAILED",error=type(e).__name__+": "+str(e)),replace=True)
    if root.is_dir():
        base.atomic(root/"exit-code",str(rc)+"\n",replace=True)
        if rc==0:base.publish(root/"terminal.json",dict(status="R25_G1_BATCH2_COMPLETE_NOT_ORACLE"),replace=True)
    raise SystemExit(rc)
if __name__=="__main__":main()
