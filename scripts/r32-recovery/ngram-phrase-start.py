"""R32 external M3c: train-only bidirectional statistical alignment and phrase memory.
Units are Unicode graphemes (not linguistic words). Source-only candidate selection;
dev references used only to measure occurrence, not to build or tune table.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U,math
import numpy as np
import regex,struct
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";A=D/"ngram-aligned-phrase-v1";O=D/"ngram-phrase-start-v1";M=D/"ngram-memory-v1";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
def units(s):
 s=U.normalize("NFC",s)
 # Group ASCII words/numbers and individual extended graphemes. Ignore spacing
 # for matching; graphemes are orthographic units, not Burmese words.
 a=[m.group() for m in regex.finditer(r"[A-Za-z0-9]+(?:[.,][0-9]+)*|\X",s)]
 return tuple(x.casefold() for x in a if not x.isspace())
def content(x):return any(c.isalpha() for c in "".join(x))
def occurs(t,k):
 return [i for i in range(len(t)-len(k)+1) if t[i:i+len(k)]==k]
a=rd(A/"result.json","0cde56ddd38cc845e9d8d14380270b458a5c0e5965622d169cfcbd2fffe39c61")
T=D/"ngram-token-phrase-v1";lex=rd(T/"token-lexicon.json","07b974b0b7e93a93667402d3bf20e0483800a2d7d105c89de815a4e2fd56f710")
tab={(r["direction"],tuple(r["source"]),tuple(r["target"])):r["realizations"] for r in lex["entries"]}
p=rd(M/"plan.json","d143d052eb6f191d4eff05b2a290b127d12975ae5763a13687d312750a53bddc")
old=rd(M/"result.json","b6e7df3f3500961686abd41ab0056a8ad8d41fd1c381f8700d36cf64a741c3dc");assert old["plan_sha256"]==sha(M/"plan.json")
byid={r["id"]:r for r in a["rows"]};assert len(byid)==400
def path(f,row,width):
 assert sha(f)==old["files"][str(f.relative_to(M))]
 b=f.read_bytes();s=len(row["prompt"]);k=len(row["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,width,0);pos=0;o=24;out=[]
 while True:
  x,=struct.unpack_from("<i",b,o);o+=4
  if x==-1:break
  n,nt=struct.unpack_from("<2i",b,o);o+=8;assert x==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1);pos+=n
  z=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4;assert np.isfinite(z).all()
  if s<=pos<s+k:
   z=z-z.max();out.append(z-np.log(np.exp(z).sum()))
 assert pos==s+k and o==len(b) and len(out)==k
 return out
# A source-selected phrase can start before its target prefix has been generated.
# Do not use future tokens to select it. Restrict to top8 uncertain plausible candidates;
# single-token or multi-token sequence consumption are evaluated separately.
# Reference future only labels the prediction after candidate selection.
rows=[];O.mkdir(mode=0o700)
for i,r in enumerate(p["rows"]):
 src=byid[r["id"]];assert src["direction"]==r["direction"];f=path(M/"fusion"/f"{i}-0.bin",r,64);t=path(M/"teacher"/f"{i}-0.bin",r,128)
 for j,target in enumerate(r["forced"]):
  lp=f[j];tl=t[j];tp=np.exp(tl);top=np.argsort(-lp,kind="stable")[:8];base=int(top[0]);h=r["forced"][:j];v={}
  for name in ("baseline","matched","unrelated"):
   cand=[]
   if name!="baseline":
    for x in src["metrics"][name]["candidates"]:
     for ent in tab.get((r["direction"],tuple(x["source"]),tuple(x["target"])),[]):
      seq=ent["tokens"];k=seq[0]
      if k not in top or k==base or math.exp(lp[k])<.01 or math.exp(lp[base])>.65:continue
      # Suppress if complete candidate already occurred in causal history.
      if any(h[a:a+len(seq)]==seq for a in range(len(h)-len(seq)+1)):continue
      # Deduplicate by first token using fixed support/dominance and neural score;
      # no reference lookahead. Tie-break deterministically.
      cand.append((ent["support"],x["dominance"],float(lp[k]),len(seq),tuple(seq)))
   q=lp.copy();chosen=None
   if cand:
    chosen=list(max(cand)[-1]);q[chosen[0]]+=math.log(1.5);q-=np.log(np.exp(q).sum())
   # Explicit diagnostic label: only within available frozen future; not inference.
   avail=chosen is not None and j+len(chosen)<=len(r["forced"])
   v[name]={"candidate":chosen,"gate":chosen is not None,"next_correct":bool(chosen and chosen[0]==target),"full_observable":avail,"full_match":bool(avail and chosen==r["forced"][j:j+len(chosen)]),"multi":bool(chosen and len(chosen)>1),"changed":int(q.argmax())!=base,"nll":float(-q[target]),"kl":float(np.sum(tp*(tl-q))),"top1":int(q.argmax()==target)}
  rows.append({"id":r["id"],"direction":r["direction"],"position":j,"metrics":v})
assert len(rows)==804
summary={}
for d in ("zh-my","my-zh"):
 for m in ("baseline","matched","unrelated"):
  x=[r["metrics"][m] for r in rows if r["direction"]==d]
  summary[d+"/"+m]={"positions":len(x),**{k:sum(v[k] for v in x) for k in ("gate","next_correct","full_observable","full_match","multi","changed")},**{k:float(np.mean([v[k] for v in x])) for k in ("nll","kl","top1")}}
print("RESULT",save(O/"result.json",{"status":"ACTUAL_SOURCE_PHRASE_INITIATION_FIXED_PREFIX_DIAGNOSTIC","lexicon_sha256":sha(T/"token-lexicon.json"),"alignment_sha256":sha(A/"result.json"),"logits_sha256":sha(M/"result.json"),"summary":summary,"rows":rows,"limits":"No future used in selection. Frozen reference future only measures exact sequence occurrence at chosen initiation position. Fixed gate and boost from previous replay. No sequence forcing or free generation; correct-prefix diagnostic, cannot promote."}),json.dumps(summary),flush=True)
