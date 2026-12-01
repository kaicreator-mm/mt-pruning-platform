"""Offline agreement between two native journals on their shared row ids.
Usage: python -I -B agree.py <a.jsonl> <b.jsonl> <out.json>
Reports per direction: chrF++ of A against B and of B against A, identical-output
fraction, length-finish counts, and numeral fidelity vs the panel source when the
first journal carries source text (otherwise pass a panel.json as 4th argument).
"""
import collections,json,pathlib,re,sys,unicodedata
import sacrebleu
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
def load(p):return {x["id"]:x for x in map(json.loads,pathlib.Path(p).read_text().splitlines()) if not x.get("repeat")}
def numerals(t):return collections.Counter(re.findall(r"[0-9]+","".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in t)))
def main(a,b,out,panel=None):
    A=load(a);B=load(b);ids=sorted(set(A)&set(B));src={}
    if panel:src={x["id"]:x for x in json.loads(pathlib.Path(panel).read_text())["rows"]}
    metric=sacrebleu.metrics.CHRF(word_order=2);res={}
    for d in DIRS:
        ii=[i for i in ids if A[i]["direction"]==d]
        if not ii:continue
        x=[A[i]["text"] for i in ii];y=[B[i]["text"] for i in ii]
        r=dict(rows=len(ii),chrf_a_vs_b=metric.corpus_score(x,[y]).score,chrf_b_vs_a=metric.corpus_score(y,[x]).score,
            identical=sum(p==q for p,q in zip(x,y)),length_finish_a=sum(A[i]["finish"]=="length" for i in ii),length_finish_b=sum(B[i]["finish"]=="length" for i in ii),
            tokens_a=sum(len(A[i]["raw_tokens"]) for i in ii),tokens_b=sum(len(B[i]["raw_tokens"]) for i in ii))
        if src:
            for name,J in (("a",A),("b",B)):
                r["numerals_ok_"+name]=sum(numerals(J[i]["text"])==numerals(src[i]["source"]) for i in ii)
        res[d]=r
    summ=dict(mean_chrf_a_vs_b=sum(r["chrf_a_vs_b"] for r in res.values())/len(res),mean_chrf_b_vs_a=sum(r["chrf_b_vs_a"] for r in res.values())/len(res),identical=sum(r["identical"] for r in res.values()),rows=sum(r["rows"] for r in res.values()))
    o=dict(a=str(a),b=str(b),directions=res,summary=summ,limitations="Agreement between two automatic systems; not quality against a human reference unless one side is such a reference.")
    pathlib.Path(out).open("x").write(json.dumps(o,indent=1));print(json.dumps(summ));[print(d,json.dumps(r)) for d,r in res.items()]
if __name__=="__main__":main(*sys.argv[1:5])
