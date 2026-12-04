"""Builder-only synthetic mechanical probe, not independent qualification or training admission."""
import argparse,fcntl,importlib.util,json,math,pathlib as P,time
from prepare_scale import need,sha,read,save,EOS
from train_scale import BASE_SHA,MASK_SHA,verify_path,response_terms,response_counts,microbatches,durable_checkpoint,latest_checkpoint
def main(a):
    R=P.Path(a.root);out=P.Path(a.output)
    need(not out.exists(),"fresh output")
    unit=a.unit;lease=read(P.Path.home()/".cache/v100-shared-lease/lease.json")
    need(lease["project"]=="mt-pruning-platform" and lease["kind"]=="gpu" and lease["batch"]==lease["unit"]==unit and "/"+unit+".service" in P.Path("/proc/self/cgroup").read_text(),"GPU lease")
    for lock in (P.Path.home()/".cache/v100-shared-lease/lease.lock",R/"r23-admissions/pipeline.lock",R/"r23-admissions/batch.lock",P.Path.home()/"audio-kg-full-two-r10/manual-full.lock"):
        with lock.open("rb") as h:
            try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise RuntimeError("required lock not held "+str(lock))
    base=verify_path(R/"r29-k64-qlora-feas-v1/nf4-feasibility-v3.py",BASE_SHA)
    verify_path(R/"r28-mask-design/out/mask-robust64.json",MASK_SHA)
    import torch
    need(torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,0),"SM70")
    torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127)
    sp=importlib.util.spec_from_file_location("base",base);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    reader=m.Reader();start=time.monotonic();results=[]
    try:
        model=m.Model(reader);iv=m.inventory(model)
        need(iv["routed_quantized_linear"]==9024 and len(reader.used)==9649,"inventory")
        params={n:p for n,p in model.named_parameters() if p.requires_grad}
        need(len(params)==672 and sum(p.numel() for p in params.values())==10076160,"adapters")
        frozen=[(p,p._version) for p in model.parameters() if not p.requires_grad]
        opt=torch.optim.AdamW(list(params.values()),lr=5e-5)
        def block(L):
            # Deliberately unequal response lengths, very long zh-my target, small prompt.
            return [{"id":str(i),"direction":d,"response_start":s,"input_ids":[120000]+torch.randint(1000,120000,(L-2,)).tolist()+[EOS]} for i,(d,s) in enumerate([("zh-my",16),("zh-my",20),("my-zh",L-48),("my-zh",L-32)])]
        def step(L):
            b=block(L);n=response_counts(b);torch.cuda.reset_peak_memory_stats();opt.zero_grad(set_to_none=True);t=time.monotonic()
            for mb in microbatches(b):
                loss=sum(.5*x/n[d] for d,x,k in response_terms(model,mb,torch))
                need(torch.isfinite(loss).item(),"finite loss")
                loss.backward();del loss
            need(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values()),"finite grads")
            g=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.0));need(math.isfinite(g) and g>0,"gradient")
            opt.step();torch.cuda.synchronize()
            need(all(p.grad is None and p._version==v for p,v in frozen),"frozen base")
            peak=torch.cuda.max_memory_reserved();total=torch.cuda.get_device_properties(0).total_memory
            need(peak<=total-512*1024*1024,"memory headroom")
            return {"length":L,"microbatches":[len(x) for x in microbatches(b)],"peak_reserved_mib":peak/2**20,"total_mib":total/2**20,"gradient_norm":g,"seconds":time.monotonic()-t,"direction_tokens":n}
        for L in (320,512):
            x=step(L);results.append(x);print("PROBE_STEP",json.dumps(x),flush=True)
        # Checkpoint roundtrip is synthetic only. Do not leave deliverable model weights.
        import tempfile
        with tempfile.TemporaryDirectory(dir=str(out.parent)) as tmp:
            p=P.Path(tmp);state={"schema":2,"step":2,"base":BASE_SHA,"plan_sha256":"synthetic-probe","schedule_sha256":"synthetic-probe","config":{"variant":"k64","mask_sha256":MASK_SHA},"adapters":{k:v.detach().cpu() for k,v in params.items()},"optimizer":opt.state_dict(),"cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state()}
            ck=durable_checkpoint(p,state,torch);need(latest_checkpoint(p,"synthetic-probe","synthetic-probe")==ck,"checkpoint receipt")
            restored=torch.load(ck,map_location="cpu",weights_only=True)
            need(set(restored["adapters"])==set(params) and all(torch.equal(restored["adapters"][k],v.detach().cpu()) for k,v in params.items()),"adapter reload")
            opt.load_state_dict(restored["optimizer"]);torch.set_rng_state(restored["cpu_rng"]);torch.cuda.set_rng_state(restored["cuda_rng"])
        save(out,{"status":"PASS_BUILDER_SYNTHETIC_PROBE_NOT_INDEPENDENT_ADMISSION","base_sha256":BASE_SHA,"mask_sha256":MASK_SHA,"trainer_sha256":sha(P.Path(__file__).with_name("train_scale.py")),"probe_sha256":sha(P.Path(__file__)),"results":results,"checkpoint_roundtrip":True,"inventory":iv,"wall_seconds":time.monotonic()-start,"limitations":"Random synthetic tokens; no teacher data, no retained adapters, no independent review or training admission."})
        print("PROBE_COMPLETE",sha(out),flush=True)
    finally:reader.close()
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","unit","output"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
