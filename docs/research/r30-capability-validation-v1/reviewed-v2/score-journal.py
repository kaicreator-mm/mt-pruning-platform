"""Offline scoring of a native journal with the pinned scorer (no GPU): per-direction
chrF++ vs the panel references, 640-finish counts, and a paired bootstrap against a
baseline journal on the same rows. Same metric code path as evaluate-models.py.
Usage: python -I -B score-journal.py <panel.json> <journal runs.jsonl> <baseline runs.jsonl> <out.json> <label>
"""
import collections,hashlib,importlib.util,json,pathlib,random,sys
P=pathlib.Path;R=P("/home/cc/.cache/mt-pruning");DRIVER=R/"r29-depth-study-v1/depth-wave.py"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
def need(v,m):
    if not v:raise ValueError(m)
def load(p):return {x["id"]:x for x in map(json.loads,P(p).read_text().splitlines()) if not x.get("repeat")}
def main(panel,journal,base,out,label):
    need(hashlib.sha256(DRIVER.read_bytes()).hexdigest()=="cef83b1265302fe2119b0ac07bf2e6e314ba2a0cf4663bf4609aad63160aaa71","driver")
    spec=importlib.util.spec_from_file_location("old",DRIVER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    e=m.module("score").evaluator();rows=json.loads(P(panel).read_text())["rows"];byid={r["id"]:r for r in rows}
    J=load(journal);B=load(base);res={}
    for d in DIRS:
        ids=[r["id"] for r in rows if r["direction"]==d]
        if not ids:continue
        met=e["chrf_pp"]();st=e["segment_stats"](met,[J[i]["text"] for i in ids],[byid[i]["reference"] for i in ids])
        flags=[e["failure_flags"](byid[i]["source"],byid[i]["reference"],J[i]["text"],d.split("-")[1],J[i]["finish"],J[i]["tokens"]) for i in ids]
        sent={i:e["score_from_stats"](met,e["segment_stats"](met,[J[i]["text"]],[byid[i]["reference"]])) for i in ids}
        bmet=e["chrf_pp"]();bsent={i:e["score_from_stats"](bmet,e["segment_stats"](bmet,[B[i]["text"]],[byid[i]["reference"]])) for i in ids}
        diff=[sent[i]-bsent[i] for i in ids];rng=random.Random(42);n=len(diff);bo=[]
        for _ in range(2000):bo.append(sum(diff[rng.randrange(n)] for _ in range(n))/n)
        bo.sort()
        res[d]=dict(n=n,chrf_pp=e["score_from_stats"](met,st),baseline_chrf_pp=e["score_from_stats"](bmet,e["segment_stats"](bmet,[B[i]["text"] for i in ids],[byid[i]["reference"] for i in ids])),
            flags=dict(collections.Counter(f for fs in flags for f in fs)),length_finish=sum(J[i]["finish"]=="length" for i in ids),baseline_length_finish=sum(B[i]["finish"]=="length" for i in ids),
            output_tokens=sum(len(J[i]["raw_tokens"]) for i in ids),baseline_output_tokens=sum(len(B[i]["raw_tokens"]) for i in ids),
            identical_to_baseline=sum(J[i]["text"]==B[i]["text"] for i in ids),mean_diff=sum(diff)/n,ci95=(bo[50],bo[1949]),wins=sum(x>0 for x in diff),losses=sum(x<0 for x in diff),sentence_scores=sent)
    tok=sum(x["timings"]["predicted_n"] for x in J.values());ms=sum(x["timings"]["predicted_ms"] for x in J.values())
    o=dict(status="OFFLINE_PINED_SCORING_RESEARCH",label=label,journal=str(journal),journal_sha256=hashlib.sha256(P(journal).read_bytes()).hexdigest(),baseline=str(base),directions=res,decode_tok_s=1000*tok/max(1,ms),
        limitations="Automatic chrF++ vs panel references under a request-level decoding override; paired bootstrap over sentence scores is an uncertainty indicator; not a formal quality acceptance.")
    P(out).open("x").write(json.dumps(o,indent=1));print(json.dumps(dict(label=label,decode_tok_s=o["decode_tok_s"],mean=sum(v["chrf_pp"] for v in res.values())/len(res),zhmy=(res["zh-my"]["chrf_pp"]+res["my-zh"]["chrf_pp"])/2,mean_diff=sum(v["mean_diff"] for v in res.values())/len(res),length_finish=sum(v["length_finish"] for v in res.values()),baseline_length_finish=sum(v["baseline_length_finish"] for v in res.values()))))
if __name__=="__main__":main(*sys.argv[1:6])
