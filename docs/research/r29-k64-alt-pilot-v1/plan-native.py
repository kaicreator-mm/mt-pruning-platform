"""Build exact plan for the paired native K64 research evaluation; no inference."""
import hashlib,json,pathlib,time
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning")
D=R/"r29-alt-pilot-v1/delivery"
Q=D/"r29-direct-merge-v1/q4-receipt.json"
M=Q.parent/"merge-receipt.json"
B=R/"r28-flex/build/bin/llama-server"
def need(v,msg):
    if not v:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda:f.read(8<<20),b""):h.update(x)
    return h.hexdigest()
def main():
    q=json.loads(Q.read_text());m=json.loads(M.read_text())
    need(q["status"]=="COMPLETE_MATCHED_Q4_RESEARCH" and q["same_untouched"]==430 and not q["unexpected_untouched_differences"],"matched quantization")
    need(q["merge_receipt_sha256"]==sha(M) and m["mask_sha256"]=="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3","merge provenance")
    need(q["tuned_f16_sha256"]==m["output_sha256"] and m["checkpoint_sha256"]=="bca087a111c65c16ec5a6573e04b9a8046043633a70e8bae5748b68a611ad8f7","final checkpoint")
    old=json.loads((R/"r29-depth-study-v1/plan.json").read_text())
    runtime=old["runtime_hashes"]
    need(all(sha(B.parent/k)==v for k,v in runtime.items()),"exact flex runtime")
    models=[]
    for role in ("control","tuned"):
        f=P(q[role+"_path"]);s=f.stat()
        models.append(dict(name=role,path=str(f),sha256=q[role+"_q4_sha256"],bytes=s.st_size,stat=[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns],binary=str(B),ctx=2048,batch=512,n_gpu_layers=99,n_cpu_moe=0))
    receipt=dict(path=str(Q),sha256=sha(Q));now=int(time.time())
    plan=dict(scope="R29_K64_PAIRED_NATIVE_RESEARCH",max_requests=156,issued_epoch=now,expires_epoch=now+12*3600,driver_sha256=sha(D/"paired-native.py"),run_root=str(R/"r29-k64-alt24-native156"),models=models,control_and_tuned_mask_sha256=m["mask_sha256"],control_conversion_receipt=receipt,tuned_conversion_receipt=receipt,runtime_hashes=runtime)
    p=D/"native156-plan.json"
    with p.open("x") as f:json.dump(plan,f,indent=2);f.write("\n")
    print(p,sha(p))
if __name__=="__main__":main()

