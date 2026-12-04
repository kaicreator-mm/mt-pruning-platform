"""R31 scale candidate preparation. Tokenizes every eligible teacher, never admits training."""
import argparse,collections as C,hashlib,json,pathlib as P,unicodedata as U,re
DIRECTIONS=("zh-my","my-zh")
TEACHERS=("gemini","chatgpt","qwen4_max","deepseek")
EOS=120025
V=120832
MAX_LEN=1024
def need(x,msg):
    if not x: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(s): return hashlib.sha256(s.encode("utf-8")).hexdigest()
def read(p): return json.loads(p.read_text(encoding="utf-8"))
def rows(p): return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
def index(a):
    d={r["id"]:r for r in a};need(len(d)==len(a),"duplicate IDs");return d
def write(p,a):
    with p.open("x",encoding="utf-8") as f:
        for r in a:f.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n")
def save(p,x):
    with p.open("x",encoding="utf-8") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2);f.write("\n")
def norm(s):
    return "".join(c for c in U.normalize("NFKC",s).casefold() if U.category(c)[0] not in "PZC")
def stable(s): return digest("r31-scale-v1|"+s)
def split_source(a):
    need(len(a)==4000 and len({r["group_id"] for r in a})==4000,"source/group cardinality")
    need(C.Counter(r["direction"] for r in a)=={"zh-my":2000,"my-zh":2000},"source balance")
    dev=set()
    for d in DIRECTIONS:
        # Source-only stratification. No teacher target or confidence used.
        for dom in sorted({r["domain"] for r in a if r["direction"]==d}):
            g=sorted((r for r in a if r["direction"]==d and r["domain"]==dom),key=lambda r:stable(r["group_id"]))
            need(len(g)*15%100==0,"domain quota")
            dev.update(r["id"] for r in g[:len(g)*15//100])
    need(len(dev)==600,"holdout 600 (original 400 + reserve 200)")
    return dev
def tri(s):return {s[i:i+3] for i in range(len(s)-2)}
class Guard:
    """Exact plus >=.80 trigram Jaccard. Indexed against protected strings."""
    def __init__(self,strings):
        self.exact=set(strings)-{""};self.g=[tri(s) for s in sorted(self.exact)]
        self.inv=C.defaultdict(list)
        for j,g in enumerate(self.g):
            if len(g)>=10:
                for t in g:self.inv[t].append(j)
    def check(self,s):
        if not s:return "empty_normalized"
        if s in self.exact:return "exact_overlap"
        g=tri(s)
        if len(g)<10:return None
        c=C.Counter(j for t in g for j in self.inv.get(t,()))
        for j,n in c.items():
            if n/(len(g)+len(self.g[j])-n)>=.80:return "near_overlap"
        return None
def main(a):
    from transformers import AutoTokenizer
    R=P.Path(a.root); W=R/"r31-wave01-teacher-v1"; inp=P.Path(a.input);out=P.Path(a.output)
    need(sha(inp)==a.input_sha,"input sha")
    src=rows(inp);dev=split_source(src)
    pi=W/"source-audit-and-panel-index.json"
    need(sha(pi)=="99b211a5ffab8d16b4f6355161895c6d7a9ecb04e03d6d0a1e43c46cedb47a70","panel index")
    panels={};k128={};runs=[]
    for b in read(pi)["batches"]:
        p=P.Path(b["path"]);need(sha(p)==b["sha256"],"panel sha")
        panel=index(read(p)["rows"]);need(len(panel)==400 and not set(panel)&set(panels),"panel cardinality")
        panels.update(panel)
        k=R/f"r31-wave01-k128-b{b['batch']:02d}"/"K128_Q4"
        need((k/"complete.json").is_file(),"native batch incomplete")
        c=read(k/"complete.json");p=k/"runs.jsonl";need(sha(p)==c["journal_sha256"],"journal sha")
        jr=rows(p);rr=index([r for r in jr if not r["repeat"]]);need(len(jr)==402 and set(rr)==set(panel),"journal exact IDs")
        for r in jr:
            need(r["model_sha256"]=="5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619" and r["direction"]==panel[r["id"]]["direction"],"model/dir")
            if r["repeat"]:need(r["raw_tokens"]==rr[r["id"]]["raw_tokens"] and r["text"]==rr[r["id"]]["text"],"repeat determinism")
        k128.update(rr);runs.append({"batch":b["batch"],"journal_sha256":sha(p),"rows":len(rr),"finish":dict(C.Counter(r["finish"] for r in rr.values()))})
    need(set(panels)==set(k128)=={r["id"] for r in src},"full native/panel coverage")
    corpus=R/"run-d01b-r19/corpus/corpus.jsonl";fd=R/"r31-k64-small-v1/flores-zhmy200.json"
    need(sha(corpus)=="9caa788d82dea867889bdac6e62c0f1a3ff1b6d4b3ccd7cad19ba74c5a98a0c4" and sha(fd)=="2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63","protected pins")
    protected={norm(r[key]) for r in rows(corpus)+read(fd)["rows"] for key in ("source","reference") if r.get(key)}
    gold=Guard(protected)
    dev_strings={norm(r["source"]) for r in src if r["id"] in dev}
    # Protect all holdout alternatives (even if later rejected) against training leakage.
    dev_strings.update(norm(t["target"]) for r in src if r["id"] in dev for t in r["candidates"].values())
    dev_strings.update(norm(k128[i]["text"]) for i in dev if i in k128 and k128[i]["finish"]=="eos")
    holdout=Guard(dev_strings)
    tokenizer=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
    tok=AutoTokenizer.from_pretrained(str(tokenizer),local_files_only=True,trust_remote_code=False)
    need(tok.eos_token_id==EOS,"EOS");special=set(tok.all_special_ids)
    def token_candidate(r,target,teacher,check,native=None):
        reasons=[];p=panels[r["id"]];s=p["prompt_ids"];t=target
        if not t.strip() or "\ufffd" in t:reasons.append("empty_or_replacement")
        if any(U.category(c)=="Cc" and c not in "\r\n\t" for c in t):reasons.append("invalid_control")
        if check.get("direct_state")=="material" or not check.get("eligible_for_provisional_selection",True):reasons.append("known_error_or_invalid")
        if native and native["finish"]!="eos":reasons.append("native_not_eos")
        if not re.search("[\u1000-\u109f]" if r["direction"]=="zh-my" else "[\u3400-\u9fff]",t):reasons.append("wrong_script")
        if re.search(r"(.{16,}?)\1{2,}",norm(t)):reasons.append("long_repeated_span")
        if norm(t)==norm(r["source"]):reasons.append("copied_source")
        if gold.check(norm(t)):reasons.append("protected_target_overlap")
        if r["id"] not in dev and holdout.check(norm(t)):reasons.append("holdout_target_overlap")
        tt=tok.encode(t,add_special_tokens=False)
        if U.normalize("NFC",tok.decode(tt,skip_special_tokens=False,clean_up_tokenization_spaces=False)).strip()!=U.normalize("NFC",t).strip():reasons.append("roundtrip")
        if special.intersection(tt) or any(type(i) is not int or not 0<=i<V for i in s+tt):reasons.append("special_or_range")
        if len(tt)+1<5:reasons.append("target_too_short")
        if len(s)+len(tt)+1>MAX_LEN:reasons.append("over_1024")
        return {"teacher":teacher,"target":target,"target_sha256":digest(target),"input_ids":s+tt+[EOS] if not reasons else None,"response_start":len(s),"total_tokens":len(s)+len(tt)+1,"target_tokens":len(tt)+1,"reasons":sorted(set(reasons)),"review_state":"candidate_only_not_approved","checks":check,"native_finish":native["finish"] if native else None}
    output={"train":[],"dev":[]};counts=C.Counter();rejections=C.Counter()
    for r in src:
        i=r["id"];need(r["source"]==panels[i]["source"] and r["direction"]==panels[i]["direction"],"exact source pairing")
        split="dev" if i in dev else "train"
        source_errors=[]
        if gold.check(norm(r["source"])):source_errors.append("protected_source_overlap")
        if split=="train" and holdout.check(norm(r["source"])):source_errors.append("holdout_source_overlap")
        cand={t:token_candidate(r,r["candidates"][t]["target"],t,r["candidates"][t]["checks"]) for t in TEACHERS}
        if i in k128:cand["k128"]=token_candidate(r,k128[i]["text"],"k128",{},k128[i])
        for t,c in cand.items():
            counts[(split,r["direction"],t,"eligible" if c["input_ids"] is not None and not source_errors else "excluded")]+=1
            for x in c["reasons"]:rejections[(t,x)]+=1
        output[split].append({**{k:r[k] for k in ("id","group_id","direction","domain","length_group","source","suggested_teacher","priority")},"source_sha256":digest(r["source"]),"split":split,"source_errors":source_errors,"candidates":cand,"status":"HOLD"})
    out.mkdir(mode=0o700,exist_ok=False)
    for split,rs in output.items():write(out/f"{split}-candidates.jsonl",rs)
    report={"status":"CANDIDATE_PREPARATION_ONLY_NOT_TRAINING_ADMITTED","input_sha256":sha(inp),"rows":{s:len(r) for s,r in output.items()},"direction_counts":{s:dict(C.Counter(x["direction"] for x in r)) for s,r in output.items()},"holdout_ids_sha256":digest("\n".join(sorted(dev))),"native_batches":runs,"protected_strings":len(protected),"holdout_strings":len(dev_strings),"eligible_by_teacher":[{"split":s,"direction":d,"teacher":t,"state":v,"rows":n} for (s,d,t,v),n in sorted(counts.items())],"rejections":[{"teacher":t,"reason":k,"rows":n} for (t,k),n in sorted(rejections.items())],"available_source_rows":{s:dict(C.Counter(r["direction"] for r in rs if not r["source_errors"] and any(c["input_ids"] is not None for c in r["candidates"].values()))) for s,rs in output.items()},"files":{p.name:{"sha256":sha(p),"bytes":p.stat().st_size} for p in out.iterdir()},"limitations":"All teacher outputs are candidates only. Source/teacher rights and semantic selection unresolved. 600 holdout candidates including original 400; select reviewed 400, no held-out row enters training. Exact/near character isolation is not semantic dedup. 1024 token storage is not GPU qualification."}
    save(out/"candidate-manifest.json",report);print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--input",required=True);p.add_argument("--input-sha",required=True);p.add_argument("--output",required=True);main(p.parse_args())
