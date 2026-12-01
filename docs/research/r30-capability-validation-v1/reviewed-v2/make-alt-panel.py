"""Panel for teacher generation on the 480 tokenized ALT train candidates
(pinned r29-alt-scale-v1 files): prompt_ids from train.tokens.jsonl, text from
train.jsonl. Usage: python -I -B make-alt-panel.py <out.json> <rows: train|dev> [max_rows]
"""
import hashlib,json,pathlib,sys,collections
A=pathlib.Path("/home/cc/.cache/mt-pruning/r29-alt-scale-v1")
PINS={"train.tokens.jsonl":"5ac4ccd317f84f38e0f5442485847fc87a1288f202d0b5590a12edd6e1693ba1","dev-balanced.tokens.jsonl":"a567fb9c4702ec9d4354335572a7f65e36694ee2134e3b433449dc5cf1950649","train.jsonl":"30465b1f6a0444f974c41e67326526fa74135a0a9503f2116f58967fbd2a92f0","dev.jsonl":"28ea010b3325dac2d95db714ef3bf2fc0318564a8f7673377f87d19743fbe2d0"}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(v,m):
    if not v:raise ValueError(m)
def main(out,split,limit):
    tok=A/("train.tokens.jsonl" if split=="train" else "dev-balanced.tokens.jsonl");raw=A/(split+".jsonl")
    for p in (tok,raw):need(sha(p)==PINS[p.name],"pin "+p.name)
    src={x["id"]:x for x in map(json.loads,raw.read_text().splitlines())};rows=[]
    for x in map(json.loads,tok.read_text().splitlines()):
        y=src[x["id"]];need(y["article"]==x["article"] and y["direction"]==x["direction"],"source binding")
        rows.append(dict(id=("t:" if split=="train" else "d:")+x["id"],alt_id=x["id"],article=x["article"],direction=x["direction"],split=split,source=y["source"],reference=y["target"],prompt_ids=x["input_ids"][:x["response_start"]]))
    need(len(rows)==(480 if split=="train" else 42),"row count")
    if limit and limit<len(rows):
        per=collections.Counter();cut=[];n=limit//6
        for r in rows:
            if per[r["direction"]]<n:cut.append(r);per[r["direction"]]+=1
        rows=cut
    b=json.dumps(dict(status="ALT_%s_TEACHER_PANEL_RESEARCH"%split.upper(),source="ALT official %s candidates, pinned r29-alt-scale-v1"%split,rows=rows),ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
    with pathlib.Path(out).open("xb") as f:f.write(b)
    print(json.dumps(dict(out=out,sha256=hashlib.sha256(b).hexdigest(),rows=len(rows),directions=dict(collections.Counter(r["direction"] for r in rows)))))
if __name__=="__main__":main(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 0)
