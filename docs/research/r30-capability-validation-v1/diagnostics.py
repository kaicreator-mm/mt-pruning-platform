"""Supplementary R30 metric diagnostics, not a change to frozen acceptance metric."""
import argparse,collections,hashlib,json,pathlib,re,unicodedata
from sacrebleu.metrics import CHRF
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning")
T=R/"r30-k128-alt-v1/run"
D=R/"r30-alt-native126-v1/run"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
def sha(b):return hashlib.sha256(b).hexdigest()
def need(v,m):
    if not v:raise ValueError(m)
def norm(s):return unicodedata.normalize("NFC",s)
def digits(s):return re.findall(r"[0-9]+","".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in s))
def cycle(tokens):
    # Consecutive repeated token blocks rather than global vocabulary diversity.
    for size in range(4,min(64,len(tokens)//4)+1):
        for i in range(len(tokens)-4*size+1):
            block=tokens[i:i+size]
            if len(set(block))>=2 and block*4==tokens[i:i+size*4]:return True
    return False
def summarize(panel,rows):
    need(len(panel)==len(rows)==42 and [x["id"] for x in panel]==[x["id"] for x in rows],"exact dev order")
    report={}
    for d in DIRS:
        rr=[(x,y) for x,y in zip(panel,rows) if x["direction"]==d]
        need(len(rr)==7 and all(x["direction"]==y["direction"] for x,y in rr),"direction")
        a=[norm(y["text"]) for x,y in rr];b=[norm(x["reference"]) for x,y in rr]
        findings=[]
        for x,y in rr:
            t=y["tokens"];s=x["source"];ref=x["reference"];hyp=y["text"]
            old=len(t)>=16 and len(set(t))<.5*len(t)
            rep=cycle(t)
            sd,rd,hd=digits(s),digits(ref),digits(hyp)
            f=[]
            if old:f.append("low_token_diversity")
            if rep:f.append("consecutive_token_cycle")
            if sd!=hd:f.append("source_digit_rendering_diff")
            if rd!=hd:f.append("reference_digit_rendering_diff")
            if y["finish"]!="eos":f.append("non_eos")
            if not hyp.strip():f.append("empty")
            if f:findings.append(dict(id=x["id"],flags=f,source_digits=sd,reference_digits=rd,hypothesis_digits=hd))
        report[d]={"chrf_pp_nfc":CHRF(word_order=2).corpus_score(a,[b]).score,"chrf_char_nfc":CHRF(word_order=0).corpus_score(a,[b]).score,"counts":dict(collections.Counter(f for v in findings for f in v["flags"])),"findings":findings}
    return report
def main():
    p=argparse.ArgumentParser();p.add_argument("--prefix",action="store_true");p.add_argument("--self-test",action="store_true");a=p.parse_args()
    if a.self_test:
        need(cycle([1,2,3,4]*4) and not cycle([1,2,3,4,1,5,2,3,4,1,2,3,4,5,1,2]),"cycle fixture")
        need(digits("၁၂:၃၀")==["12","30"],"Myanmar decimals")
        print("PASS_DIAGNOSTIC_FIXTURE");return
    pb=(T/"panel.json").read_bytes();need(sha(pb)=="aa1ccc8801d7c40323e0b6b9e13a6552ded687e2a0ef86da92c0c7319fc118cc","panel")
    panel=[x for x in json.loads(pb)["rows"] if x["split"]=="dev"]
    raw=(T/"runs.jsonl").read_bytes();rows=[json.loads(x) for x in raw.splitlines() if x]
    need(len(rows)>=42,"teacher prefix")
    result={"K128_F16":summarize(panel,rows[:42])}
    if not a.prefix:
        c=json.loads((T/"complete.json").read_text());need(sha(raw)==c["journal_sha256"] and c["rows"]==90,"teacher terminal")
        c2=json.loads((D/"complete.json").read_text()); rb=(D/"result.json").read_bytes();need(sha(rb)==c2["result_sha256"] and c2["requests"]==126,"student terminal")
        rr=json.loads(rb)
        for n in ("K64_base","K64_alt24","K96_base"):
            b=(D/n/"runs.jsonl").read_bytes();need(sha(b)==rr["journal_sha256"][n],"student journal")
            result[n]=summarize(panel,[json.loads(x) for x in b.splitlines()])
    print(json.dumps({"status":"SUPPLEMENTARY_DIAGNOSTIC_ONLY","prefix":a.prefix,"panel_sha256":sha(pb),"models":result,"limitations":"NFC char-only chrF is supplementary; low diversity is not degeneration, cycle flag heuristic only. Digit differences include legitimate written-number and time formats. No semantic verdict."},ensure_ascii=False))
if __name__=="__main__":main()
