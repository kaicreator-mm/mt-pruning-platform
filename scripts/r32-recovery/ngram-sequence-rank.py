"""External phrase memory: source-only lexical coverage reranking of actual existing outputs.
No new generation and no reference-driven candidate selection. Diagnostic only.
"""
import pathlib as P,json,hashlib,unicodedata as U,collections as C
import regex,numpy as np
from sacrebleu.metrics import CHRF
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-sequence-rank-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
def units(s):return tuple(m.group().casefold() for m in regex.finditer(r"[A-Za-z0-9]+(?:[.,][0-9]+)*|\X",U.normalize("NFC",s)) if not m.group().isspace())
def occurs(x,y):return any(x[i:i+len(y)]==y for i in range(len(x)-len(y)+1))
lex=rd(D/"ngram-aligned-phrase-v1/lexicon.json","ad294bd878069388ca637e3a8448cf6598f1bf6a59cbe131232e48a37b10dd99")
p=D/"ngram-shadow-free-v1/result.json";x=rd(p,"620be69711e2c89f80c06be3e5f3d7e3d9ca10b9aec8c76add03fe768a25dfc2")
for k,h in x["files"].items():assert sha(p.parent/k)==h
metric=CHRF(word_order=2);rows=[];summary={}
for d in ("zh-my","my-zh"):
 tab={tuple(e["source"]):e for e in lex["entries"] if e["direction"]==d}
 a=[r for r in x["rows"] if r["direction"]==d];assert len(a)==8
 def select(s):
  s=units(s);cand=[]
  for i in range(len(s)):
   for n in range(1,min(6,len(s)-i)+1):
    k=s[i:i+n]
    if k in tab:cand.append((i,n,tab[k]))
  cand.sort(key=lambda z:(-z[1],-z[2]["support"],-z[2]["dominance"],z[0],z[2]["target"]))
  used=set();out=[]
  for i,n,e in cand:
   q=set(range(i,i+n))
   if q&used:continue
   used|=q;out.append(e)
  return out
 for i,r in enumerate(a):
  v=r["modes"];modes=["1","2","3"];assert all(k in v for k in modes)
  # all candidates share same-hook runtime, no reference used to rank.
  results={}
  for label,s in (("matched",r["source"]),("unrelated",a[(i+1)%len(a)]["source"])):
   candidates=select(s);targetweights={}
   for e in candidates:
    k=tuple(e["target"]);w=float(e["dominance"])*len(k)
    targetweights[k]=max(targetweights.get(k,0),w)
   scores={m:sum(w for k,w in targetweights.items() if occurs(units(v[m]["text"]),k))/max(1e-30,sum(targetweights.values())) for m in modes}
   # Prefer existing joint candidate on ties; no automatic quality promotion.
   choice=max(modes,key=lambda m:(scores[m],m=="3",m=="1"))
   results[label]={"selected":choice,"scores":scores,"phrase_count":len(targetweights),"selection_changed_vs_joint":choice!="3"}
  # Only here use reference for evaluation.
  ch={m:metric.sentence_score(v[m]["text"],[r["reference"]]).score for m in modes}
  rows.append({"id":r["id"],"direction":d,"selection":results,"sentence_chrf":ch})
 a=[r for r in rows if r["direction"]==d];z={}
 for label in ("matched","unrelated"):
  n=[r["selection"][label] for r in a];v=np.array([r["sentence_chrf"][r["selection"][label]["selected"]]-r["sentence_chrf"]["3"] for r in a]);rng=np.random.default_rng(127);ix=rng.integers(0,len(a),(10000,len(a)))
  z[label]={"n":len(a),"with_phrases":sum(t["phrase_count"]>0 for t in n),"changed_vs_joint":sum(t["selection_changed_vs_joint"] for t in n),"mean_delta_vs_joint":float(v.mean()),"ci95":np.quantile(v[ix].mean(1),[.025,.975]).tolist()}
 z["joint_mean"]=float(np.mean([r["sentence_chrf"]["3"] for r in a]));z["target_informed_oracle_mean"]=float(np.mean([max(r["sentence_chrf"].values()) for r in a]))
 summary[d]=z
O.mkdir(mode=0o700)
f=O/"result.json"
with f.open("x") as h:json.dump({"status":"ACTUAL_EXISTING_SEQUENCE_RERANK_DIAGNOSTIC","source_result_sha256":sha(p),"lexicon_sha256":sha(D/"ngram-aligned-phrase-v1/lexicon.json"),"summary":summary,"rows":rows,"limits":"16 exposed native sources, candidate pool from previously generated same-hook modes1/2/3, lexical coverage only, unrelated source control, joint tie fallback. Reference used only after selection for evaluation and target-informed oracle; not independent quality or generation improvement."},h,sort_keys=True,indent=2)
print("RESULT",sha(f),json.dumps(summary),flush=True)
