"""Reuse exact previous semantic evidence and prepare focused independent review.
No consensus-only candidate, or prior model score, is automatically admitted."""
import argparse,collections as C,hashlib,json,pathlib as P
from prepare_scale import sha,read,rows,index,write,save,need,digest,DIRECTIONS,norm,tri
from assemble_approved import atomic_files,valid_tokens
def main(a):
    base=P.Path(a.candidates);m=read(base/"candidate-manifest.json")
    need(sha(base/"candidate-manifest.json")==a.manifest_sha,"manifest");atomic_files(m,base)
    prior=P.Path(a.prior);direct=P.Path(a.direct)
    need(sha(prior)==a.prior_sha and sha(direct)==a.direct_sha,"previous evidence pins")
    old=index(rows(prior));dr={(r["id"],r["teacher"]):r for r in rows(direct)}
    data=index(rows(base/"train-candidates.jsonl")+rows(base/"dev-candidates.jsonl"))
    need(len(data)==4000 and len(old)==2890,"source counts")
    supported=[];gap=[];excluded=C.Counter();counts=C.Counter()
    # No need to revisit the 266 truncated K128 rows. All underlying candidates remain preserved.
    for i,r in sorted(data.items()):
        if r["source_errors"]:continue
        opts={t:c for t,c in r["candidates"].items() if c["input_ids"] is not None and c["total_tokens"]<=512}
        if not opts:continue
        good={}
        for t,c in opts.items():
            ev=dr.get((i,t));e=ev.get("evidence",[]) if ev else []
            if ev:need(ev["target"]==c["target"],"direct target")
            vs={x["verdict"] for x in e}
            if "material" in vs or "minor_or_uncertain" in vs:continue
            p=old.get(i,{}).get(t,{})
            if "no_material_issue_observed" in vs:
                good[t]={"kind":"DIRECT_DIAGNOSTIC","evidence":e}
            elif p.get("a")==4 and p.get("f")==2 and not p.get("e") and p.get("uncertain") is False:
                good[t]={"kind":"HISTORICAL_LLM_SCREEN","judge_model":old[i]["judge_model"],"receipt":old[i]["receipt"],"assessment":p}
        common={k:r[k] for k in ("id","group_id","direction","split","domain","length_group","source","source_sha256")}
        # deterministic blind relabeling; no teacher identity in review input.
        import random
        order=sorted(opts);random.Random(int(digest("focused-review|"+i)[:16],16)).shuffle(order)
        labels={chr(65+j):t for j,t in enumerate(order)}
        item={**common,"candidates":{k:opts[t]["target"] for k,t in labels.items()}}
        key={"id":i,"mapping":{k:{"teacher":t,"target_sha256":opts[t]["target_sha256"]} for k,t in labels.items()}}
        evidence={k:good[t] for k,t in labels.items() if t in good}
        if good:
            supported.append((item,key,{"id":i,"prior_supported_labels":evidence,"status":"PREVIOUS_SCREEN_EVIDENCE_NOT_FINAL_ADMISSION"}))
        else:gap.append((item,key,{"id":i,"prior_supported_labels":{},"status":"NEW_SEMANTIC_REVIEW_REQUIRED"}))
        counts[(r["split"],r["direction"],"previous_supported" if good else "gap")]+=1
    out=P.Path(a.output);out.mkdir(mode=0o700,exist_ok=False)
    # Keep all 3,502? actual 3,502 viable rows: full review context without new API generation.
    # Prior support receives priority; for the new screening focus on zh-my only.
    for name,subset in (("prior-supported",supported),("new-zh-my",[r for r in gap if r[0]["direction"]=="zh-my"]),("new-my-zh-reserve",[r for r in gap if r[0]["direction"]=="my-zh"])):
        subset.sort(key=lambda x:(x[0]["split"],x[0]["direction"],digest("queue|"+x[0]["id"])))
        write(out/(name+".jsonl"),[x[0] for x in subset])
        write(out/(name+"-key.jsonl"),[x[1] for x in subset])
        write(out/(name+"-evidence.jsonl"),[x[2] for x in subset])
    report={"status":"FOCUSED_REVIEW_READY_TRAINING_HOLD","candidate_manifest_sha256":a.manifest_sha,"historical_semantic_sha256":a.prior_sha,"direct_evidence_sha256":a.direct_sha,"owner_permission_comment":7414290418,"counts":[{"split":s,"direction":d,"state":v,"rows":n} for (s,d,v),n in sorted(counts.items())],"minimum_additional_supported_before_dedup":{"zh-my_train":max(0,1000-counts[("train","zh-my","previous_supported")]),"zh-my_dev":max(0,200-counts[("dev","zh-my","previous_supported")]),"my-zh_train":max(0,1000-counts[("train","my-zh","previous_supported")]),"my-zh_dev":max(0,200-counts[("dev","my-zh","previous_supported")])},"limits":"Prior scores and direct diagnostics not independent gold. Reviewer must decide exact target, semantic adequacy and provenance; no training approval generated. Known material, truncated, structurally invalid or over-budget outputs excluded; no external paid request.","files":{p.name:{"sha256":sha(p),"bytes":p.stat().st_size} for p in sorted(out.iterdir())}}
    save(out/"review-manifest.json",report);print(json.dumps(report,ensure_ascii=False),flush=True);print("MANIFEST_SHA",sha(out/"review-manifest.json"))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("candidates","manifest-sha","prior","prior-sha","direct","direct-sha","output"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
