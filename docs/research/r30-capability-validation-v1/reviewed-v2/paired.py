"""Paired uncertainty between two models in an evaluate-models.py result (pure Python).
Per direction: mean per-sentence chrF++ difference, paired bootstrap 95% CI (seed 42),
win/loss/tie counts, 640-finish counts. Corpus chrF++ itself comes from aggregated
n-gram statistics; this bootstrap over sentence scores is an uncertainty indicator.
Usage: python paired.py <result.json> <modelA> <modelB>
"""
import json,random,sys
def main(path,a,b):
    d=json.load(open(path,encoding="utf-8"));out={}
    for dr,z in d["directions"].items():
        if not z or a not in z:continue
        ids=sorted(z[a]["sentence_scores"]);diff=[z[a]["sentence_scores"][i]-z[b]["sentence_scores"][i] for i in ids]
        rng=random.Random(42);n=len(diff);bs=[]
        for _ in range(2000):bs.append(sum(diff[rng.randrange(n)] for _ in range(n))/n)
        bs.sort();out[dr]=dict(n=n,mean_diff=sum(diff)/n,ci95=(bs[50],bs[1949]),wins=sum(x>0 for x in diff),losses=sum(x<0 for x in diff),ties=sum(x==0 for x in diff),corpus_a=z[a]["chrf_pp"],corpus_b=z[b]["chrf_pp"],length_finish=(z[a].get("length_finish"),z[b].get("length_finish")))
    print("%-6s %4s %9s %7s %7s  %-19s %5s %5s %5s  lenfin"%("dir","n","mean_diff","corpusA","corpusB","ci95","win","loss","tie"))
    for dr,v in out.items():print("%-6s %4d %+9.3f %7.2f %7.2f  [%+.2f, %+.2f] %5d %5d %5d  %s"%(dr,v["n"],v["mean_diff"],v["corpus_a"],v["corpus_b"],v["ci95"][0],v["ci95"][1],v["wins"],v["losses"],v["ties"],v["length_finish"]))
if __name__=="__main__":main(*sys.argv[1:4])
