"""Assemble explicitly reviewed candidate rows into a balanced K64 training package.
No consensus-only or unlicensed candidate can silently enter the train/dev files.
"""
import argparse,collections as C,hashlib,json,pathlib as P
from prepare_scale import need,sha,digest,read,rows,index,write,save,norm,DIRECTIONS,TEACHERS,EOS,V,Guard,tri
def atomic_files(manifest,base):
    for name,entry in manifest["files"].items():
        p=base/name;need(p.is_file() and sha(p)==entry["sha256"] and p.stat().st_size==entry["bytes"],"file pin "+name)
def valid_tokens(r,maxlen):
    t=r["input_ids"];s=r["response_start"]
    need(isinstance(t,list) and type(s) is int and 0<s<len(t)<=maxlen and len(t)-s>=5 and t[-1]==EOS and EOS not in t[s:-1] and all(type(i) is int and 0<=i<V for i in t),"invalid token row "+r["id"])
def validate_rights(rights,teacher,source_sha):
    need(rights["status"]=="CLEARED_FOR_MODEL_TRAINING" and rights["candidate_source_sha256"]==source_sha,"source rights not cleared")
    for key in ("source",teacher):
        x=rights["permissions"].get(key,{})
        need(x.get("allowed") is True and isinstance(x.get("evidence"),str) and x["evidence"].strip(),"rights missing "+key)
def select(a):
    CAND=P.Path(a.candidates);man=CAND/"candidate-manifest.json";review=P.Path(a.review);rights=P.Path(a.rights);out=P.Path(a.output)
    need(sha(man)==a.manifest_sha and sha(review)==a.review_sha and sha(rights)==a.rights_sha,"input digest")
    m=read(man);rights_doc=read(rights);atomic_files(m,CAND)
    decisions=index(rows(review));source=index(rows(CAND/"train-candidates.jsonl")+rows(CAND/"dev-candidates.jsonl"))
    need(set(decisions)<=set(source) and bool(decisions),"review IDs must belong to frozen source set")
    need(1000<=a.train_per_direction<=1700 and a.max_len in (320,512,1024),"stage bounds")
    selected={"train":[],"dev":[]};reasons=C.Counter()
    for i,d in decisions.items():
        r=source[i];need(d["source_sha256"]==r["source_sha256"],"decision source pin "+i)
        if d["verdict"] in ("REJECT","HOLD"):
            need(bool(d.get("reason")),"rejection reason");reasons["review_"+d["verdict"].lower()]+=1;continue
        need(d["verdict"]=="ACCEPT" and d.get("semantic_review")=="PASS" and bool(d.get("evidence")),"explicit semantic acceptance "+i)
        t=d["teacher"];need(t in r["candidates"],"unknown teacher");c=r["candidates"][t]
        need(d["target_sha256"]==c["target_sha256"]==digest(c["target"]),"target pin "+i)
        validate_rights(rights_doc,t,m["input_sha256"])
        need(c["input_ids"] is not None and not r["source_errors"] and not c["reasons"],"structural quarantine "+i)
        if len(c["input_ids"])>a.max_len:reasons["stage_length_limit"]+=1;continue
        x={"id":i,"article":r["group_id"],"direction":r["direction"],"input_ids":c["input_ids"],"response_start":c["response_start"],"source":r["source"],"target":c["target"],"teacher":t,"source_sha256":r["source_sha256"],"target_sha256":c["target_sha256"],"domain":r["domain"],"length_group":r["length_group"],"review_evidence":d["evidence"]}
        valid_tokens(x,a.max_len);selected[r["split"]].append(x)
    # Select from fixed holdout before training; all accepted source/target strings
    # are checked for exact or near duplicate reuse, including cross-direction reuse.
    reasons["unreviewed_held"]=len(source)-len(decisions)
    dev=[];train=[];bydir=C.Counter();used=set();grams=[];inverted=C.defaultdict(list)
    weights={"daily":25,"business":20,"narrative":15,"education":10,"context":10,"entities":8,"colloquial":8,"technical":4}
    def unique(x):
        vals=[norm(x["source"]),norm(x["target"])]
        if len(set(vals))<2 or any(v in used for v in vals):return False
        for v in vals:
            g=tri(v)
            if len(g)<10:continue
            cs=C.Counter(j for t in g for j in inverted[t])
            if any(n/(len(g)+len(grams[j])-n)>=.80 for j,n in cs.items()):return False
        for v in vals:
            used.add(v);g=tri(v);j=len(grams);grams.append(g)
            if len(g)>=10:
                for t in g:inverted[t].append(j)
        return True
    for split,cap,dest in (("dev",200,dev),("train",a.train_per_direction,train)):
        for d in DIRECTIONS:
            pool=[r for r in selected[split] if r["direction"]==d]
            groups={dom:sorted([r for r in pool if r["domain"]==dom],key=lambda r:digest(split+"|"+r["id"])) for dom in sorted({r["domain"] for r in pool})}
            cnt=C.Counter();n=0
            while n<cap and any(groups.values()):
                dom=min((k for k,v in groups.items() if v),key=lambda k:(cnt[k]/weights.get(k,1),k))
                x=groups[dom].pop(0)
                if unique(x):dest.append(x);n+=1;cnt[dom]+=1
                else:reasons["selected_exact_or_near_duplicate"]+=1
            need(n==cap,"insufficient reviewed unique "+split+" rows "+d)
            if split=="train":bydir[d]=n
    need(not ({r["article"] for r in train}&{r["article"] for r in dev}),"group overlap")
    out.mkdir(mode=0o700,exist_ok=False)
    for name,a2 in (("train",train),("dev",dev)):
        a2.sort(key=lambda r:r["id"])
        write(out/f"{name}.jsonl",[{k:r[k] for k in ("id","article","direction","input_ids","response_start")} for r in a2])
        write(out/f"{name}-lineage.jsonl",a2)
    report={"status":"REVIEW_SELECTED_DATASET_PENDING_EXECUTION_ADMISSION","candidate_manifest_sha256":sha(man),"review_sha256":sha(review),"rights_sha256":sha(rights),"max_len":a.max_len,"train_rows":len(train),"dev_rows":len(dev),"train_directions":dict(bydir),"dev_directions":dict(C.Counter(r["direction"] for r in dev)),"exclusions":dict(reasons),"teachers":dict(C.Counter(r["teacher"] for r in train)),"files":{p.name:{"sha256":sha(p),"bytes":p.stat().st_size} for p in out.iterdir()}}
    save(out/"dataset-manifest.json",report);print(json.dumps(report,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("candidates","manifest-sha","review","review-sha","rights","rights-sha","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--train-per-direction",type=int,default=1000);p.add_argument("--max-len",type=int,default=512)
    select(p.parse_args())
