"""Quantize tuned K64 with pinned native tool; compare untouched Q4 tensors to existing control."""
import hashlib,json,os,pathlib,subprocess,sys,time
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning")
D=R/"r29-alt-pilot-v1/delivery/r29-direct-merge-v1"
B=R/"r20-r1/build/bin"
CONTROL=R/"r28-candidates/robust64-q4_k_m.gguf"
CONTROL_SHA="b0bcd20f43f76cf4a7a54cc55148413f4962c001508d2209e6d4968409ac4731"
def need(v,msg):
    if not v:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()
def tensor_sha(t):
    h=hashlib.sha256();view=memoryview(t.data).cast("B")
    for i in range(0,len(view),8<<20):h.update(view[i:i+(8<<20)])
    return h.hexdigest()
def main():
    sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"))
    import gguf
    lease=json.loads((P.home()/".cache/v100-shared-lease/lease.json").read_text())
    need(lease["project"]=="mt-pruning-platform" and lease["batch"]=="r29-k64-native-q4-v1" and lease["kind"]=="cpu","lease")
    mr=D/"merge-receipt.json";m=json.loads(mr.read_text());f=P(m["output"])
    need(m["status"]=="COMPLETE_DIRECT_F16_MERGE_RESEARCH_ONLY" and m["merged"]==336 and sha(f)==m["output_sha256"],"F16 merge receipt")
    need(sha(CONTROL)==CONTROL_SHA,"exact control Q4")
    binary=B/"llama-quantize";need(sha(binary)=="a063c8dea6bf2a670f4436d68e39c040de2c504b01e022ee6ea27a852915ecbd","quantizer")
    libs={p.name:sha(p) for p in sorted(B.glob("lib*.so"))}
    env=os.environ.copy();env["LD_LIBRARY_PATH"]=str(R/"r20-r1/conda/lib")
    out=D/"k64-alt24-q4_k_m.gguf";need(not out.exists(),"fresh output")
    start=time.monotonic()
    with (D/"quantize.log").open("xb") as log:
        subprocess.run([str(binary),str(f),str(out),"Q4_K_M","16"],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    ctrl=gguf.GGUFReader(CONTROL);tuned=gguf.GGUFReader(out)
    ct={t.name:t for t in ctrl.tensors};tt={t.name:t for t in tuned.tensors}
    need(set(ct)==set(tt) and len(ct)==766,"tensor inventory")
    changed={r["name"] for r in m["merge_stats"]}
    same=0;unexpected=[];effective=0
    for k,t in ct.items():
        u=tt[k];need(t.tensor_type==u.tensor_type and tuple(t.shape)==tuple(u.shape),"Q4 type/shape "+k)
        equal=tensor_sha(t)==tensor_sha(u)
        if k not in changed:
            if equal:same+=1
            else:unexpected.append(k)
        elif not equal:effective+=1
    need(effective>0,"nonempty quantized delta")
    status="COMPLETE_MATCHED_Q4_RESEARCH" if not unexpected else "CONTROL_PROVENANCE_MISMATCH_REQUANTIZE_CONTROL"
    res={"status":status,"merge_receipt_sha256":sha(mr),"tuned_f16_sha256":m["output_sha256"],"tuned_q4_sha256":sha(out),"control_q4_sha256":CONTROL_SHA,"control_path":str(CONTROL),"tuned_path":str(out),"quantizer_sha256":sha(binary),"runtime_hashes":libs,"quantize_log_sha256":sha(D/"quantize.log"),"same_untouched":same,"unexpected_untouched_differences":unexpected,"changed_quantized_targets":effective,"seconds":time.monotonic()-start,"limitations":"Q4 tensor byte comparison, not translation quality; unchanged control tensors must match before using existing control."}
    (D/"q4-receipt.json").write_text(json.dumps(res,indent=2)+"\n")
    print("COMPLETE",json.dumps(res),flush=True)
    need(not unexpected,"control quantization mismatch; preserve result")
if __name__=="__main__":main()

