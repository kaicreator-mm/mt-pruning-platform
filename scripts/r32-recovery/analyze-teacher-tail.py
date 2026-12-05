"""R32: quantify teacher tail coverage at actual response prediction positions.
Reuses raw no-observer evidence; does not regenerate any sequence or authorize training.
"""
import pathlib as P,json,hashlib,sys,struct,collections as C,math
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";W=D/"teacher-cache-v1";V=R/"r32-capability-recovery-v1"
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(p.read_text())
def lse(z):
    m=z.max();return float(m+np.log(np.exp(z-m).sum()))
def raw(p,meta,width,on=0):
    b=p.read_bytes();o=24
    magic,nv,s,total,w,obs=struct.unpack_from("<6i",b)
    assert (magic,nv,s,total,w,obs)==(0x52333231,120832,meta[0],meta[1],width,on)
    pos=0
    while True:
        start=struct.unpack_from("<i",b,o)[0];o+=4
        if start==-1:break
        n,nt=struct.unpack_from("<2i",b,o);o+=8
        assert start==pos and n==(min(32,s-pos) if pos<s else 1) and nt==0
        z=np.frombuffer(b,dtype="<f4",count=nv,offset=o).astype(np.float64);o+=nv*4;pos+=n
        assert np.isfinite(z).all()
        yield pos-1,z
    assert pos==total and o==len(b)
def tails(x):
    z=lse(x);p=np.exp(x-z)
    top=np.sort(np.partition(p,len(p)-1024)[-1024:])[::-1]
    c=np.cumsum(top)
    return {str(k):max(0.,float(1-c[k-1])) for k in (64,256,1024)}
def summarize(rr):
    return {"positions":len(rr),"tail":{str(k):{"mean":float(np.mean([r["tail"][str(k)] for r in rr])),"p95":float(np.quantile([r["tail"][str(k)] for r in rr],.95)),"max":max(r["tail"][str(k)] for r in rr),"gt_1pct":sum(r["tail"][str(k)]>.01 for r in rr),"gt_10pct":sum(r["tail"][str(k)]>.1 for r in rr)} for k in (64,256,1024)}}
c=read(W/"complete.json");p=read(W/"plan.json");t=read(W/"sparse-targets.json")
assert sha(W/"complete.json")=="26a706ceb12ed269c082d40cd2e964e75ecd6e2440b7666760fd09f8d4623af5"
assert sha(W/"sparse-targets.json")==c["targets_sha256"] and sha(W/"plan.json")==c["plan_sha256"]
by={r["id"]:r for r in t["rows"]};out=[]
for i,r in enumerate(p["rows"]):
    name=f"{i}-0.bin";f=W/"teacher"/name;assert sha(f)==c["raw"][name]["sha256"]
    s=r["response_start"];q=by[r["id"]]["targets"]
    for pos,x in raw(f,(s,len(r["input_ids"])-1),128):
        if pos<s-1:continue
        v=q[pos-s+1];assert v["position"]==pos and v["target_token"]==r["input_ids"][pos+1]
        tail=tails(x);assert abs(tail["64"]-math.exp(v["tail_logp"]))<1e-9
        out.append(dict(id=r["id"],direction=r["direction"],split=r["split"],phase="first_response" if pos==s-1 else "response",position=pos,eos=v["target_token"]==120025,tail=tail))
assert len(out)==2471
groups={}
for d in ("zh-my","my-zh"):
    for phase in ("first_response","response"):
        groups[d+"/"+phase]=summarize([r for r in out if r["direction"]==d and r["phase"]==phase])
groups["all_response"]=summarize(out)
# Calibration prefill distinction, using existing evidence only.
cal=[]
for root in (V,D):
    p=read(root/"plan.json");c=read(root/"capture-complete.json")
    for i,r in enumerate(p["rows"]):
        name=f"teacher/{i}-0.bin";f=root/name;assert sha(f)==c["files"][name]["sha256"]
        s=len(r["prompt_ids"])
        for pos,x in raw(f,(s,s+8),128):
            if pos>=s:continue
            cal.append(dict(id=r["id"],direction=r["direction"],phase="first_response" if pos==s-1 else "interior_prefill",position=pos,tail=tails(x)))
for d in ("zh-my","my-zh"):
    for phase in ("first_response","interior_prefill"):
        groups["calibration/"+d+"/"+phase]=summarize([r for r in cal if r["direction"]==d and r["phase"]==phase])
receipt={"status":"RESPONSE_POSITION_TAIL_DIAGNOSTIC_NOT_TRAINING_ADMISSION","groups":groups,"response_rows":out,"calibration_rows":cal,"cache_sha256":sha(W/"sparse-targets.json"),"limitations":"Teacher Q4, fixed historical prefixes, selected 32 ALT and 48 calibration samples; tail mass is not a guarantee of gradient fidelity or translation quality. No new teacher capture."}
f=D/"teacher-tail-diagnostic.json"
with f.open("x") as h:json.dump(receipt,h,indent=2,allow_nan=False)
print("TAIL_DIAGNOSTIC",sha(f),json.dumps(groups,ensure_ascii=False),flush=True)
