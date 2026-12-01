"""R30 paired ALT teacher/reference data admission. No training or external targets."""
import argparse,collections,hashlib,json,pathlib,random,unicodedata,re
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning"); T=R/"r30-k128-alt-v1/run"; A=R/"r29-alt-scale-v1"; D=R/"r30-k64-distill-v1"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
CAP=dict(zip(DIRS,(8,8,2,2,2,2)))
PANEL="aa1ccc8801d7c40323e0b6b9e13a6552ded687e2a0ef86da92c0c7319fc118cc"
def need(v,m):
    if not v:raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return [json.loads(x) for x in p.read_text().splitlines()]
def write(p,x):
    with p.open("x") as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")
def script_ok(t,l):
    # Conservative script presence, not a language identifier or semantic oracle.
    return bool(re.search({"zh":r"[\u3400-\u9fff]","my":r"[\u1000-\u109f]","en":r"[A-Za-z]"}[l],t))
def numerals(t):
    return collections.Counter(re.findall(r"[0-9]+","".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in t)))
def eligible(row,v,ref,special):
    p=row["prompt_ids"];rt=ref["input_ids"];s=ref["response_start"];ts=v["raw_tokens"]
    need(rt[:s]==p and ref["direction"]==row["direction"] and ref["article"]==row["article"],"reference pairing")
    need(v["direction"]==row["direction"] and v["split"]=="train" and v["id"]==row["id"],"teacher pairing")
    if v["finish"]!="eos" or not ts or ts[-1]!=120025:return "non_eos"
    if not all(type(x) is int and 0<=x<120832 for x in ts):return "invalid_tokens"
    if not (5<=len(ts)<=128 and len(p)+len(ts)<=256 and 5<=len(rt)-s<=128 and len(rt)<=256):return "paired_length_budget"
    if any(x in special for x in ts[:-1]) or any(x in special for x in rt[s:-1]):return "special_target"
    t=v["text"].strip();l=row["direction"].split("-")[1]
    if not t or not script_ok(t,l):return "target_script"
    if not 0.35<=len(t)/max(1,len(row["reference"]))<=2.8:return "reference_length_ratio"
    a,b=numerals(row["reference"]),numerals(t)
    if a and b and a!=b:return "explicit_digit_mismatch"
    return None
def select(rows,teacher,refs,special):
    selected=[];rejected=[];counts=collections.Counter()
    for row in rows:
        ref=refs[row["alt_id"]];v=teacher[row["id"]];d=row["direction"]
        reason=eligible(row,v,ref,special)
        if reason:rejected.append({"id":row["id"],"direction":d,"reason":reason});continue
        if counts[d]>=CAP[d]:continue
        counts[d]+=1
        meta=dict(id=row["alt_id"],article=row["article"],direction=d,response_start=len(row["prompt_ids"]))
        selected.append((dict(meta,input_ids=row["prompt_ids"]+v["raw_tokens"]),dict(meta,input_ids=ref["input_ids"])))
    need(counts==CAP,"insufficient eligible paired samples: "+str(dict(counts)))
    random.Random(131).shuffle(selected)
    return selected,rejected
def selftest():
    rows=[];teacher={};refs={};i=0
    for d,n in CAP.items():
        for j in range(n):
            i+=1;id=str(i);src=dict(id="train:"+id,alt_id=id,article=id,direction=d,reference={"zh":"中文测试","my":"မြန်မာစာ","en":"English text"}[d.split("-")[1]],prompt_ids=[120000,1,2])
            rows.append(src);teacher[src["id"]]=dict(id=src["id"],direction=d,split="train",finish="eos",raw_tokens=[3,4,5,6,120025],text=src["reference"])
            refs[id]=dict(article=id,direction=d,input_ids=[120000,1,2,3,4,5,6,120025],response_start=3)
    p,r=select(rows,teacher,refs,{120000,120025});need(len(p)==24 and not r,"fixture")
    teacher[rows[0]["id"]]["finish"]="length"
    try:select(rows,teacher,refs,{120000,120025})
    except ValueError:pass
    else:raise AssertionError("must reject underfilled")
    print("PASS_PAIRED_SELECTION_FIXTURE")
def main():
    from transformers import AutoTokenizer
    from sacrebleu.metrics import CHRF
    need(sha(T/"panel.json")==PANEL,"panel pin")
    c=json.loads((T/"complete.json").read_text());need(c["status"]=="COMPLETE_K128_ALT_TEACHER_AND_DEV_RESEARCH" and c["rows"]==90 and sha(T/"runs.jsonl")==c["journal_sha256"],"terminal K128")
    admission=json.loads((T/"admission.json").read_text());need(admission["model_sha256"]=="c0f31f9243f2be7c67971b3195606bbb5ed4fa9ceb035add2520480b67f38e5b","K128 provenance")
    need(sha(A/"balanced-receipt.json")=="4b7c353c31ef72528c794b812a4bef37ceb0b33f86eebe4e695ef332287f4013","ALT manifest")
    ar=json.loads((A/"balanced-receipt.json").read_text());need(sha(A/"train.tokens.jsonl")==ar["train_sha256"] and sha(A/"dev-balanced.tokens.jsonl")==ar["dev_sha256"],"ALT files")
    panel=json.loads((T/"panel.json").read_text())["rows"];j=load(T/"runs.jsonl");need(len(j)==90 and [x["id"] for x in j]==[x["id"] for x in panel],"ordered coverage")
    tr=[x for x in panel if x["split"]=="train"];need(len(tr)==48,"teacher train")
    source=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
    need(sha(source/"tokenizer.json")=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7","tokenizer")
    tok=AutoTokenizer.from_pretrained(str(source),local_files_only=True)
    need(tok.eos_token_id==120025,"eos")
    paired,rejected=select(tr,{x["id"]:x for x in j},{x["id"]:x for x in load(A/"train.tokens.jsonl")},set(tok.all_special_ids))
    dev=load(A/"dev-balanced.tokens.jsonl");need(len(dev)==42 and not ({x[0]["article"] for x in paired}&{x["article"] for x in dev}),"dev isolation")
    metric=CHRF(word_order=2);by={x["id"]:x for x in j}
    diag={d:metric.corpus_score([by[x["id"]]["text"] for x in panel if x["split"]=="dev" and x["direction"]==d],[[x["reference"] for x in panel if x["split"]=="dev" and x["direction"]==d]]).score for d in DIRS}
    out=D/"data";need(not out.exists(),"fresh data");out.mkdir(mode=0o700)
    report={}
    for arm,i in (("teacher",0),("reference",1)):
        rows=[x[i] for x in paired];p=out/(arm+".jsonl")
        with p.open("x") as f:
            for x in rows:f.write(json.dumps(x,separators=(",",":"))+"\n")
        report[arm]={"rows":len(rows),"target_tokens":sum(len(x["input_ids"])-x["response_start"] for x in rows),"sha256":sha(p)}
    need(report["teacher"]["sha256"]!=report["reference"]["sha256"],"no distinct experiment")
    write(out/"review.json",{"status":"MECHANICAL_CANDIDATE_NOT_SEMANTIC_APPROVAL","rejected":rejected,"selected_ids":[x[0]["id"] for x in paired],"selected_directions":CAP,"k128_alt_dev_chrf_pp":diag,"limitations":"Heuristic filters do not verify semantic correctness; review original reference and teacher text before training. No external teacher outputs."})
    receipt={"status":"PAIRED_ALT_DISTILLATION_CANDIDATE","teacher_terminal_sha256":sha(T/"complete.json"),"teacher_journal_sha256":c["journal_sha256"],"panel_sha256":PANEL,"arms":report,"dev_sha256":ar["dev_sha256"],"counts":CAP,"review_sha256":sha(out/"review.json"),"selection_seed":131,"limitations":"Matched examples/order/steps; target token counts differ and are recorded. No quality acceptance."}
    write(out/"receipt.json",receipt);print(json.dumps(receipt),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--self-test",action="store_true");args=a.parse_args();selftest() if args.self_test else main()
