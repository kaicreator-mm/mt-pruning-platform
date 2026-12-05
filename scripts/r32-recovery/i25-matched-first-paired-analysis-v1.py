"""I06 read-only exact request matching, paired statistics, semantic review inputs.
No training, no generation, no automatic semantic qualification.
"""
import json, hashlib, pathlib as P, sys
import numpy as np
from sacrebleu.metrics import CHRF
R=P.Path.home()/".cache/mt-pruning"
D=R/"r32-capability-recovery-v2"
O=D/"i25-matched-first-v1/evaluation"
ANCHOR="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
NATIVE_SHA="2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63"
DEV_SHA="5faf17bf38f996faf2a3fd4572ed9ea6d8a056373f497cc338018b4749deaf1e"
FUSION_JOURNAL="26a3443dca0ef8296d624836f24f59c2630a3c6755945f8d6bd2454259709ba2"
DIRS=("zh-my","my-zh")
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    return h.hexdigest()
def rd(p,h=None):
    if h: assert sha(p)==h,str(p)
    return json.loads(p.read_text())
def panel(path,h,n):
    rows=rd(path,h)["rows"]
    assert len(rows)==n and len({r["id"] for r in rows})==n
    assert set(r["direction"] for r in rows)==set(DIRS)
    assert all(r["reference"] and r["source"] for r in rows)
    return rows
def load(root,name,rows,model,h=None):
    complete=rd(root/"complete.json")
    res=rd(root/"result.json",complete["result_sha256"])
    m=res["metrics"][name]
    assert m["model_sha256"]==model
    if h: assert m["journal_sha256"]==h
    journal=root/name/"runs.jsonl"
    assert sha(journal)==m["journal_sha256"]
    allrows=[json.loads(l) for l in journal.read_text().splitlines()]
    assert len(allrows)==len(rows)+2
    assert sum(bool(r["repeat"]) for r in allrows)==2
    by={r["id"]:r for r in rows}
    seen={}; files={}
    for r in allrows:
        i=r["id"]; assert i in by and r["model_sha256"]==model and r["direction"]==by[i]["direction"]
        q=root/name/r["request_directory"]
        for filename,key in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):
            p=q/filename; assert sha(p)==r[key],str(p); files[str(p.relative_to(R))]=r[key]
        req=rd(q/"request.json"); resp=rd(q/"response.json")
        assert req["prompt"]==by[i]["prompt_ids"]
        assert resp["content"]==r["text"] and resp["tokens"]==r["raw_tokens"]
        if r["repeat"]:
            assert i in seen and (r["raw_tokens"],r["text"],req)==(seen[i][0]["raw_tokens"],seen[i][0]["text"],seen[i][1])
        else:
            assert i not in seen
            seen[i]=(r,req)
    assert set(seen)==set(by)
    return seen,files,m
def report(rows,arms):
    metric=CHRF(word_order=2)
    out={}; detail=[]
    for row in rows:
        i=row["id"]; entries={a:v[i] for a,v in arms.items()}
        req=[v[1] for v in entries.values()]; assert all(x==req[0] for x in req)
        item={k:row[k] for k in ("id","direction","source","reference")}
        item["arms"]={}
        for a,(r,_) in entries.items():
            item["arms"][a]={"text":r["text"],"finish":r["finish"],"tokens":len(r["raw_tokens"]),"score":metric.sentence_score(r["text"],[row["reference"]]).score}
        detail.append(item)
    for d in DIRS:
        v=[r for r in detail if r["direction"]==d]; assert v; ref=[r["reference"] for r in v]
        z={a:{"corpus_chrf_pp":metric.corpus_score([r["arms"][a]["text"] for r in v],[ref]).score,"length_finish":sum(r["arms"][a]["finish"]=="length" for r in v)} for a in arms}
        comparisons={}
        for a,b in (("ce","fusion"),("first","fusion"),("first","ce")):
            if a not in arms or b not in arms:continue
            diff=np.array([r["arms"][a]["score"]-r["arms"][b]["score"] for r in v])
            ix=np.random.default_rng(127).integers(0,len(v),(10000,len(v)))
            comparisons[a+"-"+b]={"mean_sentence_delta":float(diff.mean()),"paired_sentence_bootstrap_ci95":np.quantile(diff[ix].mean(1),[.025,.975]).tolist(),"improved":int((diff>1e-9).sum()),"regressed":int((diff< -1e-9).sum()),"same":int((abs(diff)<=1e-9).sum()),"text_changed":sum(r["arms"][a]["text"]!=r["arms"][b]["text"] for r in v),"worst_ids":[v[i]["id"] for i in sorted(range(len(v)),key=lambda i:(diff[i],v[i]["id"]))[:4]]}
        out[d]={"rows":len(v),"arms":z,"comparisons":comparisons}
    return out,detail
def main():
    n=panel(R/"r31-k64-small-v1/flores-zhmy200.json",NATIVE_SHA,200)
    a,files,m=load(R/"r32-anchor-fusion-native200-v1","fusion",n,ANCHOR,FUSION_JOURNAL)
    z,_=report(n,{"fusion":a})
    assert abs(z["zh-my"]["arms"]["fusion"]["corpus_chrf_pp"]-37.110449)<1e-5
    assert abs(z["my-zh"]["arms"]["fusion"]["corpus_chrf_pp"]-19.432519)<1e-5
    if len(sys.argv)==2 and sys.argv[1]=="baseline-check":
        print(json.dumps({"verified_raw_files":len(files),"baseline":z},ensure_ascii=False));return
    assert len(sys.argv)==1
    dev=panel(D/"i01-source-target-v1/development.json",DEV_SHA,16)
    summaries={};details={};resources={};allfiles=dict(files)
    for key,rows,root in (("native",n,R/"r32-i25-first-native200-v1"),("dev",dev,R/"r32-i25-first-dev16-v1")):
        if key=="dev":
            a,raw,m=load(R/"r32-i06-dev16-v1","fusion",dev,ANCHOR)
            allfiles.update(raw)
        arms={"fusion":a}
        metrics={"fusion":m}
        for name in ("ce","first"):
            model=ANCHOR if name=="fusion" else rd(D/"i25-matched-first-v1"/name/"export-result.json")["output_sha256"]
            values,raw,resource=load(root,name,rows,model)
            arms[name]=values;allfiles.update(raw);metrics[name]=resource
        summaries[key],details[key]=report(rows,arms);resources[key]=metrics
        if key=="dev":
            assert abs(summaries[key]["zh-my"]["arms"]["fusion"]["corpus_chrf_pp"]-40.124077)<1e-5
            assert abs(summaries[key]["my-zh"]["arms"]["fusion"]["corpus_chrf_pp"]-41.511501)<1e-5
    target=panel(O/"targeted-panel.json","07df31129aca6ae88dcc90c644ee36334cc28f6da542d49f1d6697ca335cdb45",20)
    base=rd(O/"targeted-fusion-baseline.json","de09bd177cfbddd538db29a0f00b2d8979baeb967b1067d4884ab68f7aa9d045")
    assert base["panel_sha256"]==sha(O/"targeted-panel.json")
    roots={"fit":R/"r32-i25-source-screen-v1/fusion","held_retention":R/"r32-i25-source-screen-v1/fusion","held_recovery":R/"r32-p0-risk-source-fusion-v1/fusion"}
    saved={r["id"]:r for r in base["rows"]}
    for file,h in base["files"].items():assert sha(R/file)==h
    allfiles.update(base["files"])
    a={}
    for row in target:
        root=roots[row["split"]];v=saved[row["id"]]
        records=[json.loads(l) for l in (root/"runs.jsonl").read_text().splitlines()]
        rec=next(r for r in records if not r["repeat"] and r["id"]==row["id"])
        q=root/rec["request_directory"]
        assert rec["model_sha256"]==ANCHOR and rec["text"]==v["text"] and rec["raw_tokens"]==v["raw_tokens"] and rec["response_sha256"]==v["response_sha256"]
        req=rd(q/"request.json");resp=rd(q/"response.json")
        assert req["prompt"]==row["prompt_ids"] and resp["content"]==rec["text"] and resp["tokens"]==rec["raw_tokens"]
        a[row["id"]]=(rec,req)
    arms={"fusion":a}
    for name in ("ce","first"):
        model=rd(D/"i25-matched-first-v1"/name/"export-result.json")["output_sha256"]
        values,raw,resource=load(R/"r32-i25-first-targeted20-v1",name,target,model)
        arms[name]=values;allfiles.update(raw)
    for split in ("fit","held_recovery","held_retention"):
        rows=[r for r in target if r["split"]==split]
        summaries[split],details[split]=report(rows,arms)
    result={"status":"ACTUAL_I25_PAIRED_RESEARCH_STATISTICS_NOT_SEMANTIC_QUALIFICATION","summary":summaries,"rows":details,"resources":resources,"verified_raw_sha256":allfiles,"limits":"Native200 exposed, dev16 source-disjoint pilot but references not independent human gold. Sentence bootstrap not corpus CI. Fit, held recovery, held retention reported separately. Metrics and worst IDs only triage; source-level semantic review and existing gates required."}
    p=O/"paired-result.json"
    with p.open("x") as f:json.dump(result,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)
    print("RESULT",sha(p),json.dumps(summaries,ensure_ascii=False))
if __name__=="__main__":main()
