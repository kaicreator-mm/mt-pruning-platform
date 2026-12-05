"""Read-only same-host candidate-vs-historical evaluation reuse preflight.
Plan pins must originate from the dispatch receipts; evaluator pins must be
established separately for each run. Does not allocate GPU or change plans.
A PASS is scoped to the same verified host/runtime/request protocol, not a
cross-host or formal-quality qualification. Optional candidate terminal
comparison checks whether an already duplicated run reproduced exact outputs.
"""
import argparse, hashlib, json
from pathlib import Path
def need(x,msg):
    if not x: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    return h.hexdigest()
def read(p,pin=None):
    if pin is not None: need(sha(p)==pin,"SHA mismatch: "+str(p))
    return json.loads(p.read_text())
def model(plan,name):
    a=[m for m in plan["models"] if m["name"]==name]
    need(len(a)==1,"model name");return a[0]
def signature(plan,m,evaluator):
    # Retain all model protocol fields; only arm label and location differ.
    return {"scope":plan["scope"],"panel_sha256":plan["panel_sha256"],"rows":plan["rows"],
            "runtime_hashes":plan["runtime_hashes"],"evaluator_sha256":evaluator,
            "model":{k:v for k,v in m.items() if k not in ("name","path")}}
def terminal(plan,m,panel):
    root=Path(plan["run_root"]); name=m["name"]
    c=read(root/"complete.json")
    need(c["status"]=="COMPLETE_GENERIC_PANEL_RESEARCH","incomplete")
    need(c["requests"]==plan["max_requests"],"incomplete request count")
    res=read(root/"result.json",c["result_sha256"])
    metric=res["metrics"][name];j=root/name/"runs.jsonl"
    need(metric["model_sha256"]==m["sha256"] and metric["model_bytes"]==m["bytes"],"model receipt")
    need(sha(j)==metric["journal_sha256"],"journal SHA")
    rows={r["id"]:r for r in panel["rows"]}
    need(len(rows)==plan["rows"],"panel rows")
    records={};count=0; repeats=0
    for line in j.read_text().splitlines():
        r=json.loads(line); i=r["id"];rep=bool(r["repeat"]); key=(i,rep)
        need(i in rows and r["direction"]==rows[i]["direction"] and r["model_sha256"]==m["sha256"],"identity")
        need(key not in records,"duplicate key")
        q=root/name/r["request_directory"]
        need(q.resolve().is_relative_to((root/name).resolve()),"path outside arm")
        req=read(q/"request.json",r["request_sha256"])
        resp=read(q/"response.json",r["response_sha256"])
        need(sha(q/"server.log")==r["server_log_sha256"],"server log SHA")
        need(req["prompt"]==rows[i]["prompt_ids"],"prompt mismatch")
        need(resp["content"]==r["text"] and resp["tokens"]==r["raw_tokens"],"response mismatch")
        records[key]=(req,r["text"],r["raw_tokens"],r["finish"])
        count+=3;repeats+=rep
    need({k[0] for k in records if not k[1]}==set(rows),"coverage")
    need(repeats==2 and len(records)==len(rows)+2 and metric["requests"]==len(records),"repeats")
    for key in records:
        if key[1]: need(records[key]==records[(key[0],False)],"repeat mismatch")
    return records,count
def main():
    p=argparse.ArgumentParser()
    for k in ("historical","historical-sha","historical-arm","historical-evaluator-sha",
              "candidate","candidate-sha","candidate-arm","candidate-evaluator-sha"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--compare-completed",action="store_true")
    a=p.parse_args()
    h=read(Path(a.historical),a.historical_sha); c=read(Path(a.candidate),a.candidate_sha)
    hm=model(h,a.historical_arm); cm=model(c,a.candidate_arm)
    s=signature(h,hm,a.historical_evaluator_sha)
    need(s==signature(c,cm,a.candidate_evaluator_sha),"distinct evaluation identity; do not reuse")
    panel=read(Path(h["panel"]),h["panel_sha256"])
    need(read(Path(c["panel"]),c["panel_sha256"])==panel,"panel mismatch")
    old,n=terminal(h,hm,panel)
    out={"status":"REUSE_CANDIDATE_SAME_HOST_SCOPED","identity":hashlib.sha256(json.dumps(s,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
         "historical_verified_raw":n,"historical_requests":len(old),"model_sha256":hm["sha256"],
         "limitations":"Caller must establish same execution host/environment and both evaluator pins from dispatch evidence. No automatic dispatch or quality promotion."}
    if a.compare_completed:
        new,m=terminal(c,cm,panel)
        need(old.keys()==new.keys(),"request coverage mismatch")
        need(all(old[k][0]==new[k][0] for k in old),"actual request mismatch")
        out.update(candidate_verified_raw=m,exact_requests=sum(old[k][0]==new[k][0] for k in old),
                   exact_outputs=sum(old[k][1:]==new[k][1:] for k in old),candidate_requests=len(new))
    print(json.dumps(out,sort_keys=True))
if __name__=="__main__":main()
