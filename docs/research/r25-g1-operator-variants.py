"""R25 G1 batch 1: anchored operator variants on two Fit witnesses.

Three single-factor CUDA variants plus Original96/L42 anchored route/MoE
controls. No full propagation, GPU ranking admission, or translation claim.
"""
import argparse,fcntl,hashlib,importlib.util,json,math,os,pathlib,platform,resource,subprocess,sys,time,traceback
P=pathlib.Path;R=P.home()/".cache/mt-pruning";D=P(__file__).resolve().parent;DRIFT=R/"r23-cuda-drift-v3";A1=R/"r25-a1-novel-primary-v1"
TEACHER="0d1fb958cefa104dfc2f187cbb74da2ed33735437160248f7bc05261b94bbc94";DRIFT_SHA="3bf3de5c7fe2dc1272c5209b9bd5978726d8bf48df97daa1090abbb77aff6ad9"
WITNESS={0:"ea4852f991d0ddc60c091c4b7d1eba90927bd5e5dc45a1bcfe9af7c0fc2ba5b0",2:"08c12c3fe9171ed24f3c70e3b25ecc01adb05ae920c0141be4c80bd28e2252b5"}
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
base=module("r25_g1_a1",D/"r25-a1-novel-primary.py")
def need(x,m):
    if not x:raise ValueError(m)
def identity():
    root=D.parent.parent;run=lambda a:subprocess.run(a,check=True,capture_output=True,text=True).stdout.strip();head=run(["git","-C",str(root),"rev-parse","HEAD"]);tree=run(["git","-C",str(root),"rev-parse","HEAD^{tree}"]);need(not run(["git","-C",str(root),"status","--porcelain"]),"dirty G1 worktree")
    return dict(head=head,tree=tree,source_sha256=base.sha(P(__file__).read_bytes()),hybrid_sha256=base.sha((D/"r23_cuda_hybrid_engine_v2.py").read_bytes()))
def met(torch,a,b):
    a=a.cpu().double();b=b.cpu().double();need(a.shape==b.shape and bool(torch.isfinite(a).all() and torch.isfinite(b).all()),"finite")
    return dict(nmse=float((a-b).square().sum()/b.square().sum().clamp_min(1e-30)),bit_equal=bool(torch.equal(a,b)),equal_fraction=float((a==b).float().mean()),max_abs=float((a-b).abs().max()))
def overlap(a,b):
    a=a.cpu();b=b.cpu();z=(a[:,:,None]==b[:,None,:]).any(-1).sum(-1);return dict(mean=float(z.double().mean()),exact_sets=int((z==a.shape[-1]).sum()),tokens=len(z))
def execute(root):
    locks=base.acquire_locks()
    try:
        import torch,torch.nn.functional as F
        need(torch.__version__=="2.5.1+cu121" and torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,0),"V100 CUDA runtime")
        drv,c,prop=base.helpers();E=c.engine_module;Hybrid=module("r25_g1_hybrid",D/"r23_cuda_hybrid_engine_v2.py").Hybrid
        ident=identity();need(not drv.preflight()["blockers"],"resources");pm=json.loads((A1/"prepare-manifest.json").read_bytes());need(pm["checkpoint_fingerprint"]==base.fingerprint(),"checkpoint stage fingerprint")
        parent=json.loads(base.pin(base.RR/"r23h-all8-one-swap-prefill-v1/plan.json",base.PARENT_PLAN));l42=next(x for x in parent["candidates"] if x["name"]=="l42_remove63_add120");original=json.loads(base.pinblob(base.SCREEN/"original.json",base.PINS["original.json"]))["candidates"]["96"]["kept"]
        masks={"original96":original,"l42":l42["kept"]};need(base.sha(base.canon(original))=="23d615b5f6e33af73c008729a34b3a0dbe9713508a5fd299b72ee9559180e8e7" and l42["mask_sha256"]==base.PARENT_MASK,"mask pins")
        drift=json.loads(base.pin(DRIFT/"drift-report.json",DRIFT_SHA));need(drift["status"]=="GPU_LAYER_DRIFT_DIAGNOSTIC_NOT_ORACLE" and len(drift["rows"])==2,"prior drift")
        need(not root.exists(),"run root exists");root.mkdir(mode=0o700,parents=True)
        plan=dict(status="R25_G1_BATCH1_ANCHORED_OPERATOR_VARIANTS_PLAN",research=ident,teacher=TEACHER,drift_report_sha256=DRIFT_SHA,witness_sha256={str(k):v for k,v in WITNESS.items()},masks={n:base.sha(base.canon(m)) for n,m in masks.items()},variants=["cpu_rmsnorm","cpu_softmax","fp64_attention"],layers=[0,1,2,3],fit_rows=[0,2],holdout_fresh="FORBIDDEN",full_propagation="NOT_RUN")
        ph=base.publish(root/"plan.json",plan);ad=dict(status="R25_G1_BATCH1_ADMITTED",plan_sha256=ph,research=ident,lock_order=["pipeline.lock","batch.lock"],gpu="exclusive after A-line terminal");ah=base.publish(root/"admission.json",ad);base.event(root,"R25_G1_BATCH1_ADMITTED",admission_sha256=ah)
        torch.set_num_threads(8);eng=Hybrid(E.Checkpoint(drv.SOURCE),mode="fp32");cfg=eng.cfg;rows_out=[];started=time.monotonic()
        def norm(x,w,variant):
            if variant=="cpu_rmsnorm":return E.rms_norm(x.cpu(),w.cpu(),cfg.eps).cuda()
            return eng.norm(x,w)
        def mlp(x,weights,expert=False):return eng.mlp(x,weights,expert)
        def experts(l,x,top,w):
            top=top.cuda();w=w.cuda();flat=top.flatten();y=torch.empty((flat.numel(),cfg.hidden),device="cuda",dtype=torch.float32)
            for expert in flat.unique().tolist():
                sl=(flat==expert).nonzero().flatten();z=x[sl//cfg.top_k];y[sl]=mlp(z,(l.gate[expert],l.up[expert],l.down[expert]),True).float()
            return (y.view(len(x),cfg.top_k,cfg.hidden)*w[:,:,None]).sum(1).bfloat16()+mlp(x,l.shared)
        def attention(l,h,cos,sin,causal,variant):
            T=len(h);x=norm(h,l.ln1,variant);q=eng.linear(x,l.wq).view(T,cfg.n_heads,cfg.head_dim).transpose(0,1);k=eng.linear(x,l.wk).view(T,cfg.n_kv,cfg.head_dim).transpose(0,1);v=eng.linear(x,l.wv).view(T,cfg.n_kv,cfg.head_dim).transpose(0,1)
            qn=norm(q,l.q_norm,variant);kn=norm(k,l.k_norm,variant);qr=qn*cos+E.rotate_half(qn)*sin;kr=kn*cos+E.rotate_half(kn)*sin;keys=kr.repeat_interleave(cfg.n_rep,dim=0);values=v.repeat_interleave(cfg.n_rep,dim=0)
            if variant=="fp64_attention":a=torch.matmul(qr.double(),keys.double().transpose(-1,-2)).bfloat16()*cfg.scaling
            else:a=torch.matmul(qr.float(),keys.float().transpose(-1,-2)).bfloat16()*cfg.scaling
            if variant=="cpu_softmax":a=F.softmax((a+causal).cpu(),dim=-1,dtype=torch.float32).bfloat16().cuda()
            else:a=F.softmax(a+causal,dim=-1,dtype=torch.float32).bfloat16()
            if variant=="fp64_attention":at=torch.matmul(a.double(),values.double()).bfloat16()
            else:at=torch.matmul(a.float(),values.float()).bfloat16()
            y=h+eng.linear(at.transpose(0,1).reshape(T,cfg.attention_width),l.wo)
            return y,dict(ln1_out=x,q_norm=q,k_norm=k,q_norm_out=qn,k_norm_out=kn,ln2=y)
        for wi in (0,2):
            wp=DRIFT/f"cpu-layer-{wi:02d}.pt";base.pin(wp,WITNESS[wi]);x=torch.load(wp,map_location="cpu",weights_only=True);need(x["teacher"]==TEACHER and set(x["layers"])==set(range(48)),"witness")
            ids=x["ids"];T=len(ids);positions=[T//2-1,T-1];cos,sin=cfg._rope(torch.arange(T));cos=cos.cuda()[None];sin=sin.cuda()[None];causal=torch.full((T,T),-torch.inf,device="cuda").triu(diagonal=1);prior=next(r for r in drift["rows"] if r["id"]==x["id"]);variants=[]
            for variant in plan["variants"]:
                layers=[];vstart=time.monotonic()
                for l in cfg.layers[:4]:
                    ref=x["layers"][l.idx];y,st=attention(l,ref["ln1"].cuda(),cos,sin,causal,variant);z=norm(y,l.ln2,variant)
                    if l.sparse:out=y+experts(l,z,ref["top"],ref["weights"])
                    else:out=y+mlp(z,l.dense)
                    metrics={k:met(torch,v,ref[k]) for k,v in st.items()};metrics["post_norm"]=met(torch,z,ref["ln2_out"]);metrics["layer_output"]=met(torch,out,ref["output"]);baseline=next(q for q in prior["layers"] if q["layer"]==l.idx)["metrics"]
                    layers.append(dict(layer=l.idx,metrics=metrics,baseline_layer_anchored=baseline["layer_anchored"],baseline_free=baseline["free_native"]))
                    print(json.dumps(dict(status="R25_G1_VARIANT_LAYER",row=wi,variant=variant,layer=l.idx,layer_nmse=metrics["layer_output"]["nmse"])),flush=True)
                variants.append(dict(name=variant,layers=layers,seconds=time.monotonic()-vstart))
            masked=[]
            for l in cfg.layers[1:4]:
                ref=x["layers"][l.idx];xx=ref["ln2_out"].cuda()
                for name,m in masks.items():
                    denied=torch.full((cfg.ckpt.num_experts,),-torch.inf);denied[m[str(l.idx)]]=0;old=l.denied;l.denied=denied.clone()
                    try:top,weights=cfg._route(l,xx.cpu(),"prefill")
                    finally:l.denied=old
                    cpu=E.expert_combine(xx.cpu(),top,weights,l.gate,l.up,l.down)+F.linear(F.silu(F.linear(xx.cpu(),l.shared[0]))*F.linear(xx.cpu(),l.shared[1]),l.shared[2])
                    topg,wg=eng.route(l,xx[None],denied.cuda()[None]);topg=topg[0];wg=wg[0];gpu=experts(l,xx,topg,wg)
                    masked.append(dict(layer=l.idx,mask=name,nmse=met(torch,gpu[positions],cpu[positions]),route=overlap(topg,top),weights=met(torch,wg.sort(-1).values,weights.sort(-1).values)))
            rows_out.append(dict(row=wi,id=x["id"],witness_sha256=WITNESS[wi],variants=variants,masked_anchored=masked))
        out=dict(status="R25_G1_BATCH1_ANCHORED_OPERATOR_VARIANTS_COMPLETE_NOT_ORACLE",plan_sha256=ph,admission_sha256=ah,research=ident,rows=rows_out,elapsed_seconds=time.monotonic()-started,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cache=eng.stats(),system=dict(platform=platform.platform(),torch=torch.__version__),full_propagation="NOT_RUN",gpu_proxy_qualification="UNQUALIFIED",next="Review variant layer-output and masked anchored errors before any batch-2 full propagation; retain exact CPU oracle")
        h=base.publish(root/"report.json",out);base.event(root,out["status"],report_sha256=h)
    finally:
        for f in locks:f.close()
def selftest():
    import torch
    a=torch.tensor([1.,2.]);b=torch.tensor([1.,3.]);m=met(torch,a,b);need(m["nmse"]>0 and not m["bit_equal"],"metric");need(met(torch,a,a)["bit_equal"],"identity");print(json.dumps(dict(status="PASS_R25_G1_BATCH1_SELFTEST",cuda="NOT_USED",real_witness="NOT_RUN")))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--selftest",action="store_true");ap.add_argument("--execute",action="store_true");ap.add_argument("--root",type=P,default=R/"r25-g1-operator-variants-v1");q=ap.parse_args();need(q.selftest!=q.execute,"mode")
    if q.selftest:selftest();return
    root=q.root;rc=0
    try:execute(root)
    except Exception as e:
        rc=1;traceback.print_exc()
        if root.is_dir():base.event(root,"R25_G1_BATCH1_FAILED",error=type(e).__name__+": "+str(e));base.publish(root/"terminal.json",dict(status="R25_G1_BATCH1_FAILED",error=type(e).__name__+": "+str(e)),replace=True)
    if root.is_dir():
        base.atomic(root/"exit-code",str(rc)+"\n",replace=True)
        if rc==0:base.publish(root/"terminal.json",dict(status="R25_G1_BATCH1_COMPLETE_NOT_ORACLE"),replace=True)
    raise SystemExit(rc)
if __name__=="__main__":main()
