"""R32 T06: small student-prefix diagnostic using already screened training sources only.
No dev/holdout training, no generated target deemed correct, no optimizer.
"""
import pathlib as P,json,hashlib,sys,struct,math
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"student-prefix-v1";E=R/"r32-student-prefix-rollout-v1";M=D/"matched-pilot-v1";N=R/"r32-matched-pilot-native200-v1"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,x):
    with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
    return sha(p)
def prep():
    assert sha(M/"plan.json")=="975c485bc7f9b373ae6affa8c5b6e1583c88a7cd3bcd56ef5bb37ce6520db2c3"
    panel=R/"r30-distill-v3/panels/alt-train480.json";assert sha(panel)=="304ec85ec33dea3007854234beda3862085d4ca6ce92b10aa15e739c368c2f5e"
    p=read(M/"plan.json");by={r["id"]:r for r in read(panel)["rows"]};rr=[]
    for r in p["rows"]["train"]:
        q=by[r["id"]];assert q["split"]=="train" and q["prompt_ids"]==r["input_ids"][:r["response_start"]];rr.append(q)
    assert len(rr)==12 and len({r["article"] for r in rr})==12
    O.mkdir(mode=0o700)
    print("ROLLOUT_PANEL",save(O/"panel.json",{"status":"T06_TRAIN_SOURCE_ROLLOUT_DIAGNOSTIC","rows":rr,"source_sha256":sha(M/"plan.json")}),flush=True)
    # paired sentence means with deterministic bootstrap, distinct from corpus score.
    assert sha(N/"result.json")=="77c867c85d4f33f8741e0eb1e14d1c68fd4c51c97524f4da5146b3b6055e08bb"
    v=read(N/"result.json");summary={}
    for d in ("zh-my","my-zh"):
        a=v["directions"][d]["ce"];b=v["directions"][d]["ce_plus_kd"];ids=sorted(a["sentence_scores"]);assert set(ids)==set(b["sentence_scores"]) and len(ids)==100
        dif=np.array([b["sentence_scores"][i]-a["sentence_scores"][i] for i in ids]);rng=np.random.default_rng(127);boot=dif[rng.integers(0,len(dif),(10000,len(dif)))].mean(1)
        tr=lambda z:{i for i,f in z["flag_ids"].items() if "truncated" in f}
        summary[d]={"corpus_delta":b["chrf_pp"]-a["chrf_pp"],"mean_paired_sentence_delta":float(dif.mean()),"ci95":np.quantile(boot,[.025,.975]).tolist(),"win_tie_loss":[int((dif>1e-9).sum()),int((abs(dif)<=1e-9).sum()),int((dif< -1e-9).sum())],"new_truncations":sorted(tr(b)-tr(a)),"fixed_truncations":sorted(tr(a)-tr(b))}
    print("PAIRED",save(O/"paired-pilot-diagnostic.json",{"status":"DEVELOPMENT_PANEL_PAIRED_DIAGNOSTIC","source_sha256":sha(N/"result.json"),"directions":summary}),json.dumps(summary),flush=True)
def select():
    p=read(M/"plan.json");by={r["id"]:r for r in p["rows"]["train"]};a=read(E/"admission.json");assert a["panel_sha256"]==sha(O/"panel.json")
    c=read(E/"complete.json");assert c["requests"]==14 and sha(E/"result.json")==c["result_sha256"]
    j=E/"base/runs.jsonl";rec=read(j.parent/"complete.json");assert sha(j)==rec["journal_sha256"]
    rows=list(map(json.loads,j.open()));u={r["id"]:r for r in rows if not r["repeat"]};assert len(rows)==14 and set(u)==set(by)
    assert all(r["model_sha256"]=="de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d" for r in rows)
    out=[]
    for i,r in by.items():
        s=r["response_start"];hist=r["input_ids"][s:];raw=u[i]["raw_tokens"]
        assert raw and all(type(x)==int and 0<=x<120832 for x in raw)
        gen=raw[:-1] if raw[-1]==120025 else raw
        # Early deviation from original teacher sequence is not necessarily semantic error.
        first=next((k for k,(x,y) in enumerate(zip(hist,gen)) if x!=y),min(len(hist),len(gen)))
        k=min(len(gen),512-s,64,max(8,first+8))
        if k<1:continue
        out.append(dict(id=i,direction=r["direction"],prompt_ids=r["input_ids"][:s],prefix=gen[:k],first_token_difference=first,student_finish=u[i]["finish"],student_generated_tokens=len(gen),historical_teacher_tokens=len(hist),prefix_source="K64 free generation",historical_target_not_reused_after_divergence=True))
    assert len(out)>=8 and {x["direction"] for x in out}=={"zh-my","my-zh"}
    with (O/"inputs.txt").open("x") as f:
        f.write(str(len(out))+"\n")
        for r in out:f.write(f'{len(r["prompt_ids"])} {len(r["prefix"])}\n'+" ".join(map(str,r["prompt_ids"]+r["prefix"]))+"\n")
    print("PREFIX_PLAN",save(O/"prefix-plan.json",{"status":"STUDENT_PREFIX_DIAGNOSTIC_NOT_TRAINING","input_sha256":sha(O/"inputs.txt"),"rollout_journal_sha256":sha(j),"rows":out,"limits":"12 training-source candidates only; token difference not a semantic error; bounded first64 generated tokens; teacher and student forced same prefix, no hook. Q4 vs MP partial offload and server-vs-probe chunking confound. No optimizer."}),flush=True)
def analyze():
    p=read(O/"prefix-plan.json");assert sha(O/"inputs.txt")==p["input_sha256"]
    def trace(f,w,r):
        b=f.read_bytes();s=len(r["prompt_ids"]);k=len(r["prefix"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,w,0)
        o=24;pos=0;out=[]
        while True:
            a=struct.unpack_from("<i",b,o)[0];o+=4
            if a==-1:break
            n,nt=struct.unpack_from("<2i",b,o);o+=8;assert a==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1);pos+=n
            x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4;assert np.isfinite(x).all()
            if pos>=s:out.append(x)
        assert pos==s+k and o==len(b) and len(out)==k+1;return out
    def lp(z):
        m=z.max();return z-(m+np.log(np.exp(z-m).sum()))
    rows=[];files={}
    for i,r in enumerate(p["rows"]):
        tf=O/"teacher"/f"{i}-0.bin";sf=O/"student"/f"{i}-0.bin";t=trace(tf,128,r);s=trace(sf,64,r)
        for f in (tf,sf):files[str(f.relative_to(O))]=sha(f)
        for j,(a,b) in enumerate(zip(t,s)):
            x,y=lp(a),lp(b);q=np.exp(x);v=dict(id=r["id"],direction=r["direction"],step=j,after_historical_token_difference=j>r["first_token_difference"],kl=float(np.sum(q*(x-y))),teacher_argmax=int(a.argmax()),student_argmax=int(b.argmax()))
            if j<len(r["prefix"]):
                k=r["prefix"][j];v.update(generated_token=k,teacher_generated_token_logp=float(x[k]),student_generated_token_logp=float(y[k]),student_replay_argmax_matches=(k==int(b.argmax())))
            rows.append(v)
    groups={}
    for d in ("zh-my","my-zh"):
        for after in (False,True):
            rr=[r for r in rows if r["direction"]==d and r["after_historical_token_difference"]==after]
            if rr:groups[d+"/"+str(after)]={"positions":len(rr),"mean_kl":float(np.mean([r["kl"] for r in rr])),"argmax_agreement":sum(r["teacher_argmax"]==r["student_argmax"] for r in rr),"teacher_low_probability_student_tokens":sum(r.get("teacher_generated_token_logp",0)<math.log(.1) for r in rr)}
    print("PREFIX_RESULT",save(O/"result.json",{"status":"STUDENT_PREFIX_DIAGNOSTIC_COMPLETE_NOT_TRAINING","plan_sha256":sha(O/"prefix-plan.json"),"files":files,"rows":rows,"groups":groups}),json.dumps(groups),flush=True)
if __name__=="__main__":{"prepare":prep,"select":select,"analyze":analyze}[sys.argv[1]]()
