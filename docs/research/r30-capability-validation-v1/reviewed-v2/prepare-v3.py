"""v3 distillation data admission from K128 teacher outputs (automatic rules,
no per-row human review): EOS, bounded length, target script, numeral
consistency with the source, length ratio, no loop, no duplicate source, no dev
overlap. Also writes the two dev sets: ALT references and pinned K128 F16
teacher outputs for the same 42 ALT dev rows.
Usage: python -I -B prepare-v3.py <out_dir> <teacher_runs.jsonl> <alt_train_panel.json> <teacher_label>
"""
import collections,hashlib,json,pathlib,re,sys,unicodedata
P=pathlib.Path;R=P("/home/cc/.cache/mt-pruning")
A=R/"r29-alt-scale-v1";K=R/"r30-k128-alt-v1/run"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en");EOS=120025;V=120832
MAX_TOTAL=320;MAX_TARGET=192
def need(v,m):
    if not v:raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return [json.loads(x) for x in p.read_text().splitlines()]
def script_ok(t,l):
    return bool(re.search({"zh":r"[\u3400-\u9fff]","my":r"[\u1000-\u109f]","en":r"[A-Za-z]"}[l],t))
def numerals(t):
    return collections.Counter(re.findall(r"[0-9]+","".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in t)))
def loop(t):
    # consecutive repetition of a >=8-char chunk four or more times
    return bool(re.search(r"(.{8,}?)\1{3,}",t))
def norm(t):return " ".join(unicodedata.normalize("NFKC",t).split()).casefold()
def reason(row,v,special):
    ts=v["raw_tokens"];s=len(row["prompt_ids"]);t=v["text"].strip();l=row["direction"].split("-")[1]
    if v["finish"]!="eos" or not ts or ts[-1]!=EOS:return "non_eos"
    if not all(type(x) is int and 0<=x<V for x in ts):return "invalid_tokens"
    if not (5<=len(ts)<=MAX_TARGET and s+len(ts)<=MAX_TOTAL):return "length"
    if any(x in special for x in ts[:-1]):return "special_token"
    if not t or not script_ok(t,l):return "target_script"
    if not 0.2<=len(t)/max(1,len(row["source"]))<=5.0:return "length_ratio"
    if numerals(row["source"])!=numerals(t):return "numerals"
    if loop(t):return "loop"
    return None
def main(out,runs,panel,teacher,special):
    need(sha(K/"panel.json")=="aa1ccc8801d7c40323e0b6b9e13a6552ded687e2a0ef86da92c0c7319fc118cc","dev panel pin")
    devpanel=[x for x in json.loads((K/"panel.json").read_text())["rows"] if x["split"]=="dev"]
    need(sha(K/"runs.jsonl")==json.loads((K/"complete.json").read_text())["journal_sha256"],"teacher dev journal")
    kd={x["id"]:x for x in load(K/"runs.jsonl") if x["split"]=="dev"};need(set(kd)=={x["id"] for x in devpanel},"dev coverage")
    dev_articles={x["article"] for x in devpanel}
    rows=json.loads(P(panel).read_text())["rows"];teach={x["id"]:x for x in load(P(runs))}
    need(set(teach)=={x["id"] for x in rows},"teacher coverage")
    seen=set();keep=[];rej=collections.Counter();bydir=collections.Counter()
    for row in rows:
        v=teach[row["id"]];need(v["model_sha256"] and v["direction"]==row["direction"],"teacher pairing")
        if row["article"] in dev_articles:rej["dev_article"]+=1;continue
        k=(row["direction"],norm(row["source"]))
        if k in seen:rej["duplicate_source"]+=1;continue
        seen.add(k);r=reason(row,v,special)
        if r:rej[r]+=1;continue
        keep.append(dict(id=row["id"],article=row["article"],direction=row["direction"],input_ids=row["prompt_ids"]+v["raw_tokens"],response_start=len(row["prompt_ids"])));bydir[row["direction"]]+=1
    out=P(out);out.mkdir(parents=True,exist_ok=False)
    def dump(name,data):
        p=out/name
        with p.open("x") as f:
            for x in data:f.write(json.dumps(x,separators=(",",":"))+"\n")
        return sha(p)
    devt=[dict(id=x["id"],article=x["article"],direction=x["direction"],input_ids=x["prompt_ids"]+kd[x["id"]]["raw_tokens"],response_start=len(x["prompt_ids"])) for x in devpanel]
    deva=load(A/"dev-balanced.tokens.jsonl");need(len(deva)==42 and sha(A/"dev-balanced.tokens.jsonl")=="a567fb9c4702ec9d4354335572a7f65e36694ee2134e3b433449dc5cf1950649","ALT dev")
    h=dict(train=dump("train.jsonl",keep),dev_teacher=dump("dev-teacher.jsonl",devt),dev_alt=dump("dev-alt.jsonl",deva))
    rec=dict(status="V3_DISTILLATION_DATA_ADMITTED_BY_AUTOMATIC_RULES",teacher=teacher,teacher_runs=str(runs),teacher_runs_sha256=sha(P(runs)),teacher_model_sha256=next(iter(teach.values()))["model_sha256"],panel=str(panel),panel_sha256=sha(P(panel)),k128_f16_dev_journal_sha256=sha(K/"runs.jsonl"),kept=len(keep),kept_by_direction=dict(bydir),rejected=dict(rej),target_tokens=sum(len(x["input_ids"])-x["response_start"] for x in keep),max_total_tokens=max(len(x["input_ids"]) for x in keep),files=h,rules=dict(max_total=MAX_TOTAL,max_target=MAX_TARGET,numerals="exact multiset of digit runs after decimal-digit normalization; mismatch rejected (teacher number errors are not trained on)",loop=r"(.{8,}?)\1{3,}",length_ratio=[0.2,5.0]),limitations="Automatic filters only; no per-row semantic review, no human gold. Teacher = K128 outputs on ALT train rows; ALT references used only for the 42-row dev set.")
    (out/"receipt.json").write_text(json.dumps(rec,indent=2,ensure_ascii=False)+"\n");print(json.dumps({k:rec[k] for k in ("kept","kept_by_direction","rejected","target_tokens","max_total_tokens","files")}),flush=True)
if __name__=="__main__":
    from transformers import AutoTokenizer
    S=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
    sp=set(AutoTokenizer.from_pretrained(str(S),local_files_only=True).all_special_ids)
    main(*sys.argv[1:5],sp)
