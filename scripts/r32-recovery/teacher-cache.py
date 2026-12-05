"""Prepare a disjoint bounded K128 teacher-prefix cache; pack no-hook raw logits.
Research candidate only, automatic historical labels are not human gold.
Usage: teacher-cache.py prepare|pack
"""
import pathlib as P,json,hashlib,sys,collections as C,unicodedata as U,struct
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";W=D/"teacher-cache-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.open()))
def norm(s):return "".join(c for c in U.normalize("NFKC",s).casefold() if not c.isspace() and not U.category(c).startswith("P"))
def dump(p,x):
    with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
    return sha(p)
def prepare():
    base=R/"r30-distill-v3/data";train=base/"train.jsonl";rec=read(base/"receipt.json")
    assert sha(train)==rec["files"]["train"]=="4c4662bfd643c529f812a4d81906bd7fe0ab071b985297ed3ce80c6d7f843d2e"
    panel=P.Path(rec["panel"]);jr=P.Path(rec["teacher_runs"])
    assert sha(panel)==rec["panel_sha256"]=="304ec85ec33dea3007854234beda3862085d4ca6ce92b10aa15e739c368c2f5e"
    assert sha(jr)==rec["teacher_runs_sha256"]=="7b18c9c7c971e5a25bf636b18fb8642095f4b0f3cb71d9843c7367b39c26f238"
    model=rec["teacher_model_sha256"];assert model=="5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"
    panelrows={r["id"]:r for r in read(panel)["rows"]};j={r["id"]:r for r in rows(jr) if not r["repeat"]}
    corpus=R/"run-d01b-r19/corpus/corpus.jsonl";native=R/"r31-k64-small-v1/flores-zhmy200.json"
    assert sha(corpus)=="9caa788d82dea867889bdac6e62c0f1a3ff1b6d4b3ccd7cad19ba74c5a98a0c4" and sha(native)=="2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63"
    protected={norm(r[k]) for r in rows(corpus)+read(native)["rows"] for k in ("source","reference")}
    dev=rows(base/"dev-alt.jsonl")+rows(base/"dev-teacher.jsonl");da={r["article"] for r in dev};candidates=C.defaultdict(list)
    for r in rows(train):
        d=r["direction"]
        if d not in ("zh-my","my-zh"):continue
        q=panelrows[r["id"]];z=j[r["id"]];s=r["response_start"];ids=r["input_ids"]
        assert q["split"]=="train" and q["direction"]==z["direction"]==d and q["article"]==r["article"]
        assert z["model_sha256"]==model and z["finish"]=="eos" and ids==q["prompt_ids"]+z["raw_tokens"] and s==len(q["prompt_ids"])
        assert 0<s<len(ids)<=320 and ids[-1]==120025 and len(ids)-s>=5 and 120025 not in ids[s:-1]
        if r["article"] in da or any(norm(t) in protected for t in (q["source"],q["reference"],z["text"])):continue
        candidates[d].append(r)
    # deterministic length quantiles, distinct articles across both directions
    used=set();picked=[]
    for d in ("zh-my","my-zh"):
        a=sorted(candidates[d],key=lambda r:(len(r["input_ids"])-r["response_start"],r["id"]))
        assert len(a)>=32
        for k in range(16):
            lo=k*len(a)//16;hi=(k+1)*len(a)//16
            b=sorted(a[lo:hi],key=lambda r:hashlib.sha256(("r32-127:"+r["id"]).encode()).hexdigest())
            v=next((r for r in b if r["article"] not in used),None)
            assert v is not None,("article distinct",d,k)
            used.add(v["article"]);picked.append(dict(v,split="train" if k%4 else "kd_holdout"))
    assert C.Counter((r["direction"],r["split"]) for r in picked)=={("zh-my","train"):12,("zh-my","kd_holdout"):4,("my-zh","train"):12,("my-zh","kd_holdout"):4}
    W.mkdir(mode=0o700)
    with (W/"inputs.txt").open("x") as f:
        f.write(str(len(picked))+"\n")
        for r in picked:
            s=r["response_start"];ids=r["input_ids"][:-1]
            f.write(f"{s} {len(ids)-s}\n"+" ".join(map(str,ids))+"\n")
    z={"status":"BOUNDED_KD_CANDIDATES_NOT_TRAINING_APPROVAL","teacher_model_sha256":model,"old_train_sha256":sha(train),"old_panel_sha256":sha(panel),"old_journal_sha256":sha(jr),"protected_corpus_sha256":sha(corpus),"native200_sha256":sha(native),"input_sha256":sha(W/"inputs.txt"),"rows":picked,"temperature":1.0,"top_k":64,"eos":120025,"limitations":"Historical automatically filtered K128 outputs, not semantic gold. Exact normalized text and old dev article guards; no independent semantic near-duplicate proof. Train/holdout articles distinct; calibration excluded. No optimizer step authorized."}
    print("KD_PLAN",dump(W/"plan.json",z),"rows",len(picked),"tokens",sum(len(r["input_ids"])-r["response_start"] for r in picked),flush=True)
def lse(z):
    m=z.max();return float(m+np.log(np.exp(z-m).sum()))
def pack():
    p=read(W/"plan.json");assert sha(W/"inputs.txt")==p["input_sha256"]
    files={};result=[];tot=0;agree=0;target_lp=[]
    for i,r in enumerate(p["rows"]):
        f=W/"teacher"/f"{i}-0.bin";b=f.read_bytes();files[f.name]={"sha256":hashlib.sha256(b).hexdigest(),"bytes":len(b)}
        s=r["response_start"];ids=r["input_ids"];total=len(ids)-1
        assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,total,128,0)
        o=24;pos=0;out=[]
        while True:
            start=struct.unpack_from("<i",b,o)[0];o+=4
            if start==-1:break
            n,nt=struct.unpack_from("<2i",b,o);o+=8;assert start==pos and n==(min(32,s-pos) if pos<s else 1) and nt==0
            x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4;assert np.isfinite(x).all()
            pos+=n
            if pos<s:continue
            # logits at position pos-1 predict input_ids[pos], including final EOS.
            target=ids[pos];k=np.argsort(-x,kind="stable")[:64];mask=np.ones(len(x),bool);mask[k]=False
            z=lse(x);top=x[k]-z;tail=lse(x[mask])-z
            assert abs(np.exp(top).sum()+np.exp(tail)-1)<1e-10
            out.append(dict(position=pos-1,target_token=target,ids=k.tolist(),top_logp=top.tolist(),tail_logp=tail,teacher_target_logp=float(x[target]-z),teacher_argmax=int(x.argmax())))
        assert pos==total and o==len(b) and len(out)==len(ids)-s
        assert [x["target_token"] for x in out]==ids[s:] and out[-1]["target_token"]==120025
        tot+=len(out);agree+=sum(x["target_token"]==x["teacher_argmax"] for x in out);target_lp.extend(x["teacher_target_logp"] for x in out)
        result.append(dict(id=r["id"],direction=r["direction"],split=r["split"],response_start=s,sequence_sha256=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest(),targets=out))
    assert len(list((W/"teacher").glob("*.bin")))==len(p["rows"])==32
    h=dump(W/"sparse-targets.json",{"status":"NO_OBSERVER_FULL_RESPONSE_KD_CANDIDATE","plan_sha256":sha(W/"plan.json"),"temperature":1.0,"top_k":64,"rows":result})
    print("KD_CACHE_COMPLETE",dump(W/"complete.json",{"status":"CACHE_CAPTURED_NOT_TRAINING_ADMITTED","plan_sha256":sha(W/"plan.json"),"targets_sha256":h,"raw":files,"response_positions":tot,"teacher_argmax_matches_historical":agree,"mean_teacher_target_nll":-float(np.mean(target_lp))}),"positions",tot,"matches",agree,flush=True)
if __name__=="__main__":
    {"prepare":prepare,"pack":pack}[sys.argv[1]]()
