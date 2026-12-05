"""R32 external M3c: train-only bidirectional statistical alignment and phrase memory.
Units are Unicode graphemes (not linguistic words). Source-only candidate selection;
dev references used only to measure occurrence, not to build or tune table.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U,math
import numpy as np
import regex
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-aligned-phrase-v1";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen"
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
def alignfit(pairs):
 # IBM1 lexical EM with fixed diagonal prior and explicit NULL; no dev data.
 sv={s:i+1 for i,s in enumerate(sorted({u for a,b in pairs for u in a}))};tv={t:i for i,t in enumerate(sorted({u for a,b in pairs for u in b}))}
 pp=[];T=np.zeros((len(sv)+1,len(tv)),dtype=np.float64)
 for a,b in pairs:
  x=np.array([0]+[sv[u] for u in a]);y=np.array([tv[u] for u in b])
  prior=np.exp(-3*abs((np.arange(len(x)-1)+.5)[:,None]/(len(x)-1)-(np.arange(len(y))+.5)[None,:]/len(y)))
  prior=np.concatenate([np.full((1,len(y)),.2),prior],axis=0)
  pp.append((x,y,prior));T[x[:,None],y[None,:]]=1.
 T/=np.maximum(T.sum(axis=1,keepdims=True),1e-30)
 for it in range(6):
  acc=np.zeros_like(T);ll=0.
  for x,y,p in pp:
   z=T[x[:,None],y[None,:]]*p;den=z.sum(axis=0);assert (den>0).all()
   ll+=float(np.log(den).sum());z/=den[None,:];np.add.at(acc,(x[:,None],y[None,:]),z)
  T=acc/np.maximum(acc.sum(axis=1,keepdims=True),1e-30)
 links=[]
 for x,y,p in pp:
  z=T[x[:,None],y[None,:]]*p;z/=z.sum(axis=0,keepdims=True)
  best=z.argmax(axis=0);a=set()
  for j,i in enumerate(best):
   if i and z[i,j]>=.18:a.add((int(i)-1,j))
  links.append(a)
 return links,{"source_vocab":len(sv),"target_vocab":len(tv),"iterations":6,"last_weighted_log_likelihood":ll}
def sym(a,b):
 b={(j,i) for i,j in b};z=a&b;union=a|b
 # grow-diag: preserve mutual anchors and add adjacent links to unaligned units.
 while True:
  sx={i for i,j in z};sy={j for i,j in z}
  add={(i,j) for i,j in union-z if (i not in sx or j not in sy) and any(abs(i-u)<=1 and abs(j-v)<=1 for u,v in z)}
  if not add:break
  z|=add
 return z
def extract(a,b,links):
 out=set();smap=C.defaultdict(set);tmap=C.defaultdict(set)
 for i,j in links:smap[i].add(j);tmap[j].add(i)
 for lo in range(len(a)):
  if lo not in smap:continue
  for hi in range(lo+1,min(len(a),lo+6)+1):
   if hi-1 not in smap:continue
   js={j for i in range(lo,hi) for j in smap[i]}
   if not js:continue
   u,v=min(js),max(js)+1
   if v-u>6 or any(i<lo or i>=hi for j in range(u,v) for i in tmap[j]):continue
   x,y=a[lo:hi],b[u:v]
   if not content(x) or not content(y):continue
   # At least one alphabetic grapheme; ignore punctuation-only and exact copies.
   if x==y:continue
   out.add((x,y))
 return out
man=rd(F/"dataset-manifest.json","b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d")
data={}
for s,n in (("train",2000),("dev",400)):
 p=F/(s+"-lineage.jsonl");assert sha(p)==man["files"][p.name]["sha256"]
 data[s]=[json.loads(x) for x in p.read_text().splitlines()];assert len(data[s])==n
for k in ("id","article","source_sha256"):assert not ({r[k] for r in data["train"]}&{r[k] for r in data["dev"]})
O.mkdir(mode=0o700);summary={};allrows=[];lex=[]
for d in ("zh-my","my-zh"):
 tr=[r for r in data["train"] if r["direction"]==d];dev=[r for r in data["dev"] if r["direction"]==d];assert len(tr)==1000 and len(dev)==200
 pairs=[(units(r["source"]),units(r["target"])) for r in tr];assert all(a and b for a,b in pairs)
 f,fs=alignfit(pairs);g,gs=alignfit([(b,a) for a,b in pairs]);counts=C.defaultdict(C.Counter);occ=C.Counter();rev=C.defaultdict(C.Counter);al=[]
 for (a,b),x,y in zip(pairs,f,g):
  z=sym(x,y);al.append((len(z),len(a),len(b)))
  for k,v in extract(a,b,z):counts[k][v]+=1;rev[v][k]+=1
  for k in {a[i:i+n] for n in range(1,7) for i in range(len(a)-n+1)}:occ[k]+=1
 tab={}
 for k,cc in counts.items():
  t,c=min(cc.items(),key=lambda q:(-q[1],q[0]));n=sum(cc.values())
  # Phrase table: 3 different training sentences, dominance in extracted pairs,
  # and conservative coverage of exact source occurrence. Reverse ambiguity reported.
  if c>=3 and c/n>=.6 and c/occ[k]>=.25:
   tab[k]={"source":list(k),"target":list(t),"support":c,"aligned_total":n,"source_occurrence":occ[k],"dominance":c/n,"source_coverage":c/occ[k],"reverse_dominance":c/sum(rev[t].values())}
 lex.extend(dict(direction=d,**v) for v in tab.values())
 def select(s):
  cand=[]
  for i in range(len(s)):
   for n in range(1,min(6,len(s)-i)+1):
    k=s[i:i+n]
    if k in tab:cand.append((i,n,tab[k]))
  cand.sort(key=lambda z:(-z[1],-z[2]["support"],-z[2]["dominance"],z[0],z[2]["target"]))
  used=set();out=[]
  for i,n,v in cand:
   q=set(range(i,i+n))
   if q&used:continue
   used|=q;out.append(dict(start=i,length=n,**v))
  return sorted(out,key=lambda z:z["start"])
 for j,r in enumerate(dev):
  a=units(r["source"]);b=units(r["target"]);ctl=units(dev[(j+1)%len(dev)]["source"])
  m={}
  for name,s in (("matched",a),("unrelated",ctl)):
   cand=select(s);hits=[];cover=set()
   for q in cand:
    k=tuple(q["target"]);at=occurs(b,k);hits.append(bool(at))
    for i in at:cover.update(range(i,i+len(k)))
   m[name]={"source_units":len(s),"candidates":cand,"target_occurrences":sum(hits),"target_units_covered":len(cover),"candidate_count":len(cand)}
  allrows.append({"id":r["id"],"direction":d,"target_units":len(b),"metrics":m})
 a=[r for r in allrows if r["direction"]==d];stats={}
 for name in ("matched","unrelated"):
  z=[r["metrics"][name] for r in a];n=sum(x["candidate_count"] for x in z);hit=sum(x["target_occurrences"] for x in z);c=sum(x["target_units_covered"] for x in z)
  stats[name]={"sentences":len(z),"sentences_with_candidates":sum(x["candidate_count"]>0 for x in z),"candidates":n,"reference_occurrences":hit,"occurrence_rate":hit/max(1,n),"target_units_covered":c,"target_units":sum(r["target_units"] for r in a)}
 summary[d]={"forward":fs,"reverse":gs,"mean_links":float(np.mean([z[0] for z in al])),"phrase_keys":len(counts),"qualified_keys":len(tab),"stats":stats}
 print("DIRECTION",d,json.dumps(summary[d]),flush=True)
lex.sort(key=lambda x:(x["direction"],x["source"]))
lsha=save(O/"lexicon.json",{"status":"EXPERIMENTAL_GRAPHEME_PHRASE_TABLE_NOT_GOLD","entries":lex,"dataset_manifest_sha256":sha(F/"dataset-manifest.json")})
print("RESULT",save(O/"result.json",{"status":"ACTUAL_TRAIN_ONLY_BIDIRECTIONAL_ALIGNMENT_HELDOUT_OCCURRENCE","lexicon_sha256":lsha,"dataset_manifest_sha256":sha(F/"dataset-manifest.json"),"summary":summary,"rows":allrows,"limits":"Orthographic grapheme units, not word segmentation; IBM1 with positional prior and grow-diag from mutual anchors, consistent phrases up to6 units; train-only counts support>=3 dominance>=.6 source occurrence coverage>=.25. Dev references only occurrence diagnostics, not semantic gold or free generation; unrelated next source can share phrases. No logits or model update. Phrase occurrence not alignment correctness."}),"LEXICON",lsha,json.dumps(summary),flush=True)
