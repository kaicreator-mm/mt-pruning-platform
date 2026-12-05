"""R32 T02: aggregate the complete matched calibration wave, reusing original two rows."""
import hashlib,json,pathlib as P,struct,collections as C
import numpy as np
R=P.Path.home()/".cache/mt-pruning";V=R/"r32-capability-recovery-v1";D=R/"r32-capability-recovery-v2"
def need(v,m):
    if not v:raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
p=load(D/"plan.json");r=load(D/"repeat-result.json");c=load(D/"capture-complete.json")
need(c["plan_sha256"]==sha(D/"plan.json") and c["repeat_sha256"]==sha(D/"repeat-result.json") and r["status"]=="PASS_NO_OBSERVER_REPEAT_GATE","wave identity")
need(p["source_plan_sha256"]==sha(V/"plan.json") and p["source_capture_sha256"]==sha(V/"capture-complete.json"),"historical identity")
v=load(V/"plan.json");vc=load(V/"capture-complete.json")
for root,rec,n in [(V,vc,8),(D,c,184)]:
    need(len(rec["files"])==n,"file coverage")
    for name,z in rec["files"].items():
        f=root/name;need(f.stat().st_size==z["bytes"] and sha(f)==z["sha256"],name)
m=load(R/"r28-mask-design/out/mask-robust64.json");m=m.get("kept") or m
need(hashlib.sha256(json.dumps(m,sort_keys=True,separators=(",",":")).encode()).hexdigest()==p["models"]["student"]["mask_sha256"],"mask")
need(set(m)==set(map(str,range(1,48))) and all(len(x)==64 and x==sorted(set(x)) and 0<=x[0]<=x[-1]<128 for x in m.values()),"mask shape")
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

positions=[];layers=[];observers=[]
for root,plan in [(V,v),(D,p)]:
    for i,row in enumerate(plan["rows"]):
        traces={}
        for model,w in (("teacher",128),("student",64)):
            off=read_trace(root/model/f"{i}-0.bin",w,False,row)
            on=read_trace(root/model/f"{i}-1.bin",w,True,row)
            need(len(off)==len(on),"step count")
            traces[model]=(off,on)
            for x,y in zip(off,on):
                need(x[:2]==y[:2],"observer position")
                observers.append(dict(id=row["id"],direction=row["direction"],phase=x[1],position=x[0],model=model,exact=bool(np.array_equal(x[2],y[2])),argmax_equal=bool(x[2].argmax()==y[2].argmax()),kl=kl(x[2],y[2])))
        for to,ta,so,sa in zip(*traces["teacher"],*traces["student"]):
            need(to[:2]==ta[:2]==so[:2]==sa[:2],"same prefix")
            pos,phase,t,_=to;s=so[2];tt=ta[3];st=sa[3]
            ids=np.argsort(-t,kind="stable")[:64];keep=np.ones(len(t),bool);keep[ids]=False
            tl=t-lse(t);sl=s-lse(s)
            pt=np.r_[np.exp(tl[ids]),np.exp(lse(t[keep])-lse(t))];ps=np.r_[np.exp(sl[ids]),np.exp(lse(s[keep])-lse(s))]
            need(abs(pt.sum()-1)<1e-10 and abs(ps.sum()-1)<1e-10,"mass")
            k=kl(t,s);ck=float(np.sum(pt*(np.log(pt)-np.log(ps))));need(-1e-10<=ck<=k+1e-9,"KL bound")
            positions.append(dict(id=row["id"],direction=row["direction"],phase=phase,position=pos,full_kl=k,coarse_kl=ck,teacher_tail=float(pt[-1]),argmax_equal=bool(t.argmax()==s.argmax())))
            for l in range(48):
                z=dict(id=row["id"],direction=row["direction"],phase=phase,position=pos,layer=l,layer_rel=rel(tt[f"l_out-{l}"],st[f"l_out-{l}"]),ffn_input_rel=rel(tt[f"ffn_norm-{l}"],st[f"ffn_norm-{l}"]))
                if l:
                    ti=tt[f"ffn_moe_topk-{l}"].astype(int);si=[m[str(l)][j] for j in st[f"ffn_moe_topk-{l}"].astype(int)]
                    w=tt[f"ffn_moe_weights_scaled-{l}"];keep=set(m[str(l)])
                    z.update(deleted_mass=float(sum(wi for j,wi in zip(ti,w) if j not in keep)/w.sum()),route_overlap=len(set(ti)&set(si)),moe_rel=rel(tt[f"ffn_moe_out-{l}"],st[f"ffn_moe_out-{l}"]))
                layers.append(z)
# Equal sample weight within direction and phase; report both counts and per-position evidence.
need(C.Counter({d:len({x["id"] for x in positions if x["direction"]==d}) for d in ("zh-my","my-zh")})=={"zh-my":24,"my-zh":24},"sample coverage")
def balanced(rr,key):
    by=C.defaultdict(list)
    for x in rr:by[x["id"]].append(float(x[key]))
    return float(np.mean([np.mean(q) for q in by.values()]))
out={"status":"MATCHED_CALIBRATION_DIAGNOSTIC_NOT_CAUSAL_OR_QUALITY","capture_sha256":sha(D/"capture-complete.json"),"groups":{},"layers":{},"observer":{},"limitations":["48 historical calibration inputs, first8 forced historical teacher tokens; no training targets or independent quality claim","K128 Q4 vs K64 MP; upstream propagation and quantization confounded; on-hook tensors diagnostic only"]}
for d in ("zh-my","my-zh"):
    for ph in ("prefill","decode"):
        key=d+"/"+ph;rr=[x for x in positions if x["direction"]==d and x["phase"]==ph]
        out["groups"][key]={"positions":len(rr),"samples":len({x["id"] for x in rr}),"argmax_equal":sum(x["argmax_equal"] for x in rr),"mean_full_kl":balanced(rr,"full_kl"),"mean_coarse_kl":balanced(rr,"coarse_kl"),"teacher_tail_p95":float(np.quantile([x["teacher_tail"] for x in rr],.95)),"teacher_tail_max":max(x["teacher_tail"] for x in rr)}
        sub=[x for x in layers if x["direction"]==d and x["phase"]==ph];by=C.defaultdict(list)
        for x in sub:by[x["layer"]].append(x)
        out["layers"][key]=[dict(layer=l,**{k:balanced(by[l],k) for k in ("layer_rel","ffn_input_rel")+(("deleted_mass","route_overlap","moe_rel") if l else ())}) for l in range(48)]
        for model in ("teacher","student"):
            q=[x for x in observers if x["direction"]==d and x["phase"]==ph and x["model"]==model]
            out["observer"][model+"/"+key]={"positions":len(q),"argmax_equal":sum(x["argmax_equal"] for x in q),"mean_kl":balanced(q,"kl"),"max_kl":max(x["kl"] for x in q)}
def write(n,x):
    f=D/n
    with f.open("x") as h:json.dump(x,h,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
    return sha(f)
out["positions_sha256"]=write("wave-positions.json",positions);out["layers_sha256"]=write("wave-layers.json",layers);out["observer_sha256"]=write("wave-observers.json",observers)
print("WAVE_ANALYSIS",write("wave-analysis.json",out),json.dumps(out["groups"],ensure_ascii=False))
for k,rr in out["layers"].items():print("HOTSPOTS",k,sorted(rr[1:],key=lambda x:-x["moe_rel"])[:5])
