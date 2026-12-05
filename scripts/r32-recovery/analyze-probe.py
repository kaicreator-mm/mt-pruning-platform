"""R32: verify native capture invariance, compare aligned trajectories, pack sparse teacher targets.
Probe is diagnostic only: two historical calibration rows, Q4 vs MP and partial offload.
"""
import hashlib,json,math,pathlib as P,struct,sys,collections as C
import numpy as np
R=P.Path.home()/".cache/mt-pruning"
D=R/"r32-capability-recovery-v1"
def need(v,m):
    if not v:raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
plan=load(D/"plan.json")
done=load(D/"capture-complete.json")
need(done["plan_sha256"]==sha(D/"plan.json"),"plan identity")
need(sha(D/"inputs.txt")==plan["input_sha256"],"inputs")
need(len(done["files"])==8,"file inventory")
for n,v in done["files"].items():
    p=D/n;need(p.stat().st_size==v["bytes"] and sha(p)==v["sha256"],n)
m=load(R/"r28-mask-design/out/mask-robust64.json");m=m.get("kept") or m
need(hashlib.sha256(json.dumps(m,sort_keys=True,separators=(",",":")).encode()).hexdigest()==plan["models"]["student"]["mask_sha256"],"mask")
need(set(m)==set(map(str,range(1,48))) and all(len(v)==64 and v==sorted(set(v)) and 0<=v[0]<=v[-1]<128 for v in m.values()),"mask IDs")
def read_trace(p,width,obs,row):
    a=p.read_bytes();off=0
    def ints(n=1):
        nonlocal off
        z=struct.unpack_from("<"+"i"*n,a,off);off+=4*n
        return z[0] if n==1 else z
    def floats(n):
        nonlocal off
        z=np.frombuffer(a,dtype="<f4",count=n,offset=off).astype(np.float64);off+=4*n
        need(np.isfinite(z).all(),"nonfinite "+p.name);return z
    magic,nv,prompt,length,w,on=ints(6)
    need((magic,nv,prompt,length,w,on)==(0x52333231,120832,len(row["prompt_ids"]),len(row["prompt_ids"])+8,width,int(obs)),"header "+p.name)
    z=[];pos=0
    while True:
        start=ints()
        if start==-1:break
        count,num=ints(2);need(start==pos and count==(min(32,prompt-pos) if pos<prompt else 1),"position")
        need(num==(378 if obs else 0),"inventory")
        logits=floats(nv);ts={}
        for _ in range(num):
            l=ints();need(0<l<128,"name length")
            n=a[off:off+l].decode("ascii");off+=l
            need(n not in ts,"duplicate")
            countv=ints();need(0<countv<=2048,"tensor count")
            ts[n]=floats(countv)
        if obs:
            expected={}
            for i in range(48):
                for tag in ("ffn_norm","l_out"):expected[f"{tag}-{i}"]=2048
                if i:
                    for tag in ("ffn_moe_logits","ffn_moe_probs","ffn_moe_probs_biased"):expected[f"{tag}-{i}"]=width
                    for tag in ("ffn_moe_topk","ffn_moe_weights_scaled"):expected[f"{tag}-{i}"]=8
                    expected[f"ffn_moe_out-{i}"]=2048
                    ids=ts[f"ffn_moe_topk-{i}"];weights=ts[f"ffn_moe_weights_scaled-{i}"]
                    need(len(set(ids))==8 and all(0<=x<width and x==int(x) for x in ids),"route IDs")
                    need((weights>=0).all() and abs(weights.sum()-2.826)<1e-4,"route normalization")
            need({n:len(v) for n,v in ts.items()}==expected,"tensor shapes")
        z.append((pos+count-1,"prefill" if pos<prompt else "decode",logits,ts));pos+=count
    need(pos==length and off==len(a),"truncated/trailing bytes")
    return z
def lse(x):
    mx=x.max();return float(mx+np.log(np.exp(x-mx).sum()))
def probs(x):return np.exp(x-lse(x))
def kl(t,s):
    a=t-lse(t);b=s-lse(s);return float(np.sum(np.exp(a)*(a-b)))
def rel(t,s):return float(np.linalg.norm(s-t)/max(1e-30,np.linalg.norm(t)))
def cosine(t,s):return float(np.dot(t,s)/max(1e-30,np.linalg.norm(t)*np.linalg.norm(s)))
equality=[];diff=[];layers=[];targets=[]
for i,row in enumerate(plan["rows"]):
    traces={}
    for n,w in (("teacher",128),("student",64)):
        off=read_trace(D/n/f"{i}-0.bin",w,False,row);on=read_trace(D/n/f"{i}-1.bin",w,True,row)
        need(len(off)==len(on),"step count")
        for a,b in zip(off,on):
            need(a[:2]==b[:2],"same position")
            equality.append(dict(model=n,id=row["id"],position=a[0],phase=a[1],exact=bool(np.array_equal(a[2],b[2])),max_abs=float(np.max(np.abs(a[2]-b[2]))),argmax_equal=bool(a[2].argmax()==b[2].argmax()),kl=kl(a[2],b[2])))
        traces[n]=on
    for t,s in zip(traces["teacher"],traces["student"]):
        need(t[:2]==s[:2],"matched cross model")
        pos,phase,tl,tt=t;sl,st=s[2:]
        # Top64 IDs with exact residual probability bucket, at T=1.
        ids=np.argsort(-tl,kind="stable")[:64]
        keep=np.ones(len(tl),dtype=bool);keep[ids]=False
        log_t=tl-lse(tl);log_s=sl-lse(sl)
        tail_t=float(np.exp(lse(tl[keep])-lse(tl)));tail_s=float(np.exp(lse(sl[keep])-lse(sl)))
        tp=np.r_[np.exp(log_t[ids]),tail_t];sp=np.r_[np.exp(log_s[ids]),tail_s]
        need(abs(tp.sum()-1)<1e-10 and abs(sp.sum()-1)<1e-10,"probability sum")
        coarse=float(np.sum(tp*(np.log(tp)-np.log(sp))))
        full=kl(tl,sl);need(-1e-10<=coarse<=full+1e-9,"coarse KL bound")
        diff.append(dict(id=row["id"],direction=row["direction"],phase=phase,position=pos,teacher_argmax=int(tl.argmax()),student_argmax=int(sl.argmax()),full_kl=full,coarse_kl=coarse,teacher_tail=tail_t,top64_overlap=len(set(ids)&set(np.argsort(-sl,kind="stable")[:64].tolist()))))
        targets.append(dict(id=row["id"],position=pos,phase=phase,temperature=1.0,token_ids=ids.tolist(),teacher_logits=tl[ids].tolist(),teacher_logsumexp=lse(tl),teacher_tail_mass=tail_t))
        for l in range(48):
            z=dict(id=row["id"],direction=row["direction"],position=pos,phase=phase,layer=l,ffn_input_rel=rel(tt[f"ffn_norm-{l}"],st[f"ffn_norm-{l}"]),layer_output_rel=rel(tt[f"l_out-{l}"],st[f"l_out-{l}"]),layer_output_cos=cosine(tt[f"l_out-{l}"],st[f"l_out-{l}"]))
            if l:
                t_ids=tt[f"ffn_moe_topk-{l}"].astype(int);s_ids=[m[str(l)][j] for j in st[f"ffn_moe_topk-{l}"].astype(int)]
                w=tt[f"ffn_moe_weights_scaled-{l}"];kept=set(m[str(l)])
                z.update(deleted_mass=float(sum(v for j,v in zip(t_ids,w) if j not in kept)/w.sum()),route_overlap=len(set(t_ids)&set(s_ids)),moe_output_rel=rel(tt[f"ffn_moe_out-{l}"],st[f"ffn_moe_out-{l}"]))
            layers.append(z)
def write(name,v):
    p=D/name
    with p.open("x") as f:json.dump(v,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
    return sha(p)
same=all(x["exact"] for x in equality)
out={"status":"MATCHED_PROBE_DIAGNOSTICS_ONLY","capture_complete_sha256":sha(D/"capture-complete.json"),"observer_bitwise_invariant":same,"observer_argmax_all_equal":all(x["argmax_equal"] for x in equality),"observer_max_abs":max(x["max_abs"] for x in equality),"observer_comparisons":equality,"paired_positions":len(diff),"direction_phase":{},"layer_diagnostics":{},"limitations":["Q4 teacher vs mixed precision student, same partial GPU-layer count; difference is not isolated pruning causality","two historical calibration examples and chunk endpoints only","not an actual translation or training qualification","capture equivalence must be evaluated before use as KD targets"]}
for d in ("zh-my","my-zh"):
    for ph in ("prefill","decode"):
        a=[x for x in diff if x["direction"]==d and x["phase"]==ph]
        out["direction_phase"][d+"/"+ph]={"positions":len(a),"mean_full_kl":float(np.mean([x["full_kl"] for x in a])),"mean_coarse_kl":float(np.mean([x["coarse_kl"] for x in a])),"mean_teacher_tail":float(np.mean([x["teacher_tail"] for x in a])),"argmax_equal":sum(x["teacher_argmax"]==x["student_argmax"] for x in a)}
        b=[x for x in layers if x["direction"]==d and x["phase"]==ph and x["layer"]>0]
        by={l:[x for x in b if x["layer"]==l] for l in range(1,48)}
        vals=[dict(layer=l,**{k:float(np.mean([x[k] for x in rr])) for k in ("layer_output_rel","ffn_input_rel","moe_output_rel","deleted_mass","route_overlap")}) for l,rr in by.items()]
        out["layer_diagnostics"][d+"/"+ph]=sorted(vals,key=lambda x:-x["moe_output_rel"])
out["position_rows_sha256"]=write("paired-positions.json",diff)
out["layer_rows_sha256"]=write("paired-layers.json",layers)
out["top64_probe_targets_sha256"]=write("top64-probe-targets.json",{"status":"DIAGNOSTIC_ONLY_NOT_TRAINING_ADMITTED","observer_bitwise_invariant":same,"rows":targets})
h=write("probe-analysis.json",out)
print(json.dumps({"sha256":h,"paired_positions":len(diff),"observer_bitwise_invariant":same,"observer_argmax_all_equal":out["observer_argmax_all_equal"],"observer_max_abs":out["observer_max_abs"],"direction_phase":out["direction_phase"],"worst_moe_layers":{k:v[:4] for k,v in out["layer_diagnostics"].items()}},ensure_ascii=False))
