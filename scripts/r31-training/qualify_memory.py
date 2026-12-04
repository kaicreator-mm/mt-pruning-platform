"""Synthetic SM70 memory qualification, no teacher data, no deliverable checkpoint."""
import argparse,fcntl,importlib.util,json,math,pathlib as P,time
from train_scale import BASE_SHA,MASK_SHA,verify_path
from prepare_scale import need,sha,read,save,EOS,V

def main(a):
    R=P.Path(a.root);receipt=P.Path(a.review)
    need(sha(receipt)==a.review_sha,"review pin")
    rv=read(receipt)
    need(rv.get("verdict")=="ACCEPT_SYNTHETIC_MEMORY_QUALIFICATION" and rv.get("code_sha256")==sha(P.Path(__file__)) and rv.get("independent_review_receipt"),"review required")
    need(a.max_len in (320,512,1024),"qualification length")
    unit=a.unit;lease=read(P.Path.home()/".cache/v100-shared-lease/lease.json")
    need(lease["project"]=="mt-pruning-platform" and lease["kind"]=="gpu" and lease["batch"]==lease["unit"]==unit and "/"+unit+".service" in P.Path("/proc/self/cgroup").read_text(),"GPU lease")
    for lock in (P.Path.home()/".cache/v100-shared-lease/lease.lock",R/"r23-admissions/pipeline.lock",R/"r23-admissions/batch.lock",P.Path.home()/"audio-kg-full-two-r10/manual-full.lock"):
        with lock.open("rb") as h:
            try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise RuntimeError("required lock not held "+str(lock))
    base=verify_path(R/"r29-k64-qlora-feas-v1/nf4-feasibility-v3.py",BASE_SHA)
    verify_path(R/"r28-mask-design/out/mask-robust64.json",MASK_SHA)
    out=P.Path(a.output);need(not out.exists(),"fresh receipt")
    import torch
    import torch.nn.functional as F
    need(torch.cuda.is_available() and torch.cuda.get_device_capability()==(7,0) and "sm_70" in torch.cuda.get_arch_list(),"V100 sm70")
    torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127)
    sp=importlib.util.spec_from_file_location("base",base);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    r=m.Reader();tic=time.monotonic();results=[]
    try:
        model=m.Model(r);iv=m.inventory(model)
        need(iv["routed_quantized_linear"]==9024 and len(r.used)==9649,"inventory")
        params={n:p for n,p in model.named_parameters() if p.requires_grad}
        need(len(params)==672 and sum(p.numel() for p in params.values())==10076160,"adapter inventory")
        frozen=[(p,p._version) for p in model.parameters() if not p.requires_grad]
        opt=torch.optim.AdamW(list(params.values()),lr=1e-4)
        for B,L in [(4,320),(2,a.max_len)]:
            torch.cuda.reset_peak_memory_stats();opt.zero_grad(set_to_none=True)
            x=torch.randint(1000,120000,(B,L),device="cuda");x[:,0]=120000;x[:,-1]=EOS
            z=model(x);s=L//2;loss=F.cross_entropy(z[:,s-1:-1,:].reshape(-1,V),x[:,s:].reshape(-1))
            need(torch.isfinite(loss).item(),"finite synthetic loss");loss.backward()
            need(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values()),"finite gradients")
            g=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.0));need(math.isfinite(g) and g>0,"gradient")
            opt.step();torch.cuda.synchronize()
            need(all(p.grad is None and p._version==ver for p,ver in frozen),"frozen base")
            peak=torch.cuda.max_memory_reserved();total=torch.cuda.get_device_properties(0).total_memory
            need(peak<=total-512*1024*1024,"512 MiB allocator headroom")
            results.append({"batch":B,"length":L,"peak_reserved_mib":peak/2**20,"total_mib":total/2**20,"loss":float(loss.detach()),"gradient_norm":g})
            del z,x,loss;opt.zero_grad(set_to_none=True)
        save(out,{"status":"PASS_SYNTHETIC_K64_MEMORY_QUALIFICATION","base_sha256":BASE_SHA,"mask_sha256":MASK_SHA,"qualified_max_len":a.max_len,"batch4_320_pass":True,"review_sha256":a.review_sha,"results":results,"inventory":iv,"wall_seconds":time.monotonic()-tic,"limitations":"Synthetic allocation/backward/optimizer test, not data training or translation quality."})
        print(out,sha(out),flush=True)
    finally:r.close()
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","review","review-sha","unit","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--max-len",type=int,required=True);main(p.parse_args())
