"""Extract sparse KD evidence only from the no-observer logits; diagnostic, not training admission."""
import hashlib,json,pathlib as P,struct,sys
import numpy as np
D=P.Path.home()/".cache/mt-pruning/r32-capability-recovery-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def need(b,s):
    if not b:raise ValueError(s)
c=load(D/"capture-complete.json");p=load(D/"plan.json");a=load(D/"probe-analysis.json")
need(c["plan_sha256"]==sha(D/"plan.json") and a["capture_complete_sha256"]==sha(D/"capture-complete.json"),"identity")
def trace(model,i,width,row):
    name=f"{model}/{i}-0.bin";f=D/name;b=f.read_bytes()
    need(hashlib.sha256(b).hexdigest()==c["files"][name]["sha256"],"trace digest")
    head=struct.unpack_from("<6i",b,0);prompt=len(row["prompt_ids"]);total=prompt+8
    need(head==(0x52333231,120832,prompt,total,width,0),"header")
    off=24;pos=0;result=[]
    while True:
        start=struct.unpack_from("<i",b,off)[0];off+=4
        if start==-1:break
        count,n=struct.unpack_from("<2i",b,off);off+=8
        need(start==pos and count==(min(32,prompt-pos) if pos<prompt else 1) and n==0,"position")
        z=np.frombuffer(b,dtype="<f4",count=120832,offset=off).astype(np.float64);off+=120832*4
        need(np.isfinite(z).all(),"logits")
        result.append((pos+count-1,"prefill" if pos<prompt else "decode",z));pos+=count
    need(pos==total and off==len(b),"end")
    return result
def lse(z):
    x=z.max()
    return float(x+np.log(np.exp(z-x).sum()))
rows=[]
for i,row in enumerate(p["rows"]):
    ts=trace("teacher",i,128,row);ss=trace("student",i,64,row)
    need(len(ts)==len(ss),"matched count")
    for t,s in zip(ts,ss):
        need(t[:2]==s[:2],"matched position")
        x,y=t[2],s[2];ids=np.argsort(-x,kind="stable")[:64]
        rem=np.ones(len(x),dtype=bool);rem[ids]=False
        tx=x-lse(x);sy=y-lse(y)
        tp=np.r_[np.exp(tx[ids]),np.exp(lse(x[rem])-lse(x))]
        sp=np.r_[np.exp(sy[ids]),np.exp(lse(y[rem])-lse(y))]
        need(abs(tp.sum()-1)<1e-10 and abs(sp.sum()-1)<1e-10,"sum")
        kl=float(np.sum(np.exp(tx)*(tx-sy)));coarse=float(np.sum(tp*(np.log(tp)-np.log(sp))))
        need(-1e-10<=coarse<=kl+1e-9,"coarse KL")
        rows.append(dict(id=row["id"],direction=row["direction"],position=t[0],phase=t[1],temperature=1.0,token_ids=ids.tolist(),teacher_logits=x[ids].tolist(),teacher_logsumexp=lse(x),teacher_tail_mass=float(tp[-1]),teacher_argmax=int(x.argmax()),student_argmax=int(y.argmax()),full_kl=kl,coarse_kl=coarse))
out={"status":"NO_OBSERVER_SPARSE_KD_PROBE_DIAGNOSTIC_NOT_ADMITTED","capture_complete_sha256":sha(D/"capture-complete.json"),"plan_sha256":sha(D/"plan.json"),"rows":rows,"limitations":"Two historical calibration inputs, partial offload, fixed prefix; not deterministic-repeat-qualified; not full generation or training dataset."}
f=D/"top64-no-observer-probe.json"
with f.open("x") as h:json.dump(out,h,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
print("NO_OBSERVER_CACHE",sha(f),len(rows))
for d in ("zh-my","my-zh"):
    for ph in ("prefill","decode"):
        rr=[r for r in rows if r["direction"]==d and r["phase"]==ph]
        print(d,ph,"positions",len(rr),"argmax_equal",sum(r["teacher_argmax"]==r["student_argmax"] for r in rr),"mean_KL",np.mean([r["full_kl"] for r in rr]),"mean_coarse_KL",np.mean([r["coarse_kl"] for r in rr]),"mean_tail",np.mean([r["teacher_tail_mass"] for r in rr]))
