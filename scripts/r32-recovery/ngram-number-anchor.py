"""Train-only numeric anchor adjacent bilingual memory. Diagnostic, not forced decoding.
Only explicitly written Unicode decimal digits; no Chinese number words or semantic gold.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U
import regex
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";O=D/"ngram-number-anchor-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
def units(s):return tuple(m.group().casefold() for m in regex.finditer(r"\p{Nd}+(?:[,，.]\p{Nd}+)*|[A-Za-z]+|\X",U.normalize("NFC",s)) if not m.group().isspace())
def number(s):
 try:
  v="".join(str(U.decimal(c)) if U.category(c)=="Nd" else "," if c=="，" else c for c in s)
  if "," in v:
   parts=v.split(".")
   if len(parts)>2:return None
   a=parts[0].split(",")
   if not (1<=len(a[0])<=3 and all(len(q)==3 for q in a[1:])):return None
   v="".join(a)+("."+parts[1] if len(parts)==2 else "")
  if regex.fullmatch(r"[0-9]+(?:\.[0-9]+)?",v):return v
 except (ValueError,TypeError):pass
 return None
def anchors(s):
 x=units(s);by=C.defaultdict(list)
 for i,k in enumerate(x):
  n=number(k)
  if n is not None:by[n].append(i)
 return x,by
def context(x,i,side,n):
 a=x[i-n:i] if side=="L" and i>=n else x[i+1:i+1+n] if side=="R" else ()
 if len(a)!=n or any(number(t) is not None for t in a) or not any(c.isalpha() for t in a for c in t):return ()
 # no punctuation-only, avoid capturing sentence crossing.
 if any(any(c in "。！？.!?၊။;；" for c in t) for t in a):return ()
 return a
def keys(x,i):
 return [(s,c) for s in ("L","R") for n in (1,2,3) if (c:=context(x,i,s,n))]
man=rd(F/"dataset-manifest.json","b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d")
trp=F/"train-lineage.jsonl";assert sha(trp)==man["files"][trp.name]["sha256"];tr=[json.loads(x) for x in trp.read_text().splitlines()];assert len(tr)==2000
panel=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")
jp=R/"r32-anchor-fusion-native200-v1/fusion/runs.jsonl";assert sha(jp)=="26a3443dca0ef8296d624836f24f59c2630a3c6755945f8d6bd2454259709ba2";j=[json.loads(x) for x in jp.read_text().splitlines()];out={r["id"]:r for r in j if not r["repeat"]};assert len(j)==202 and len(out)==200
rows=[];lex=[];summary={};reviews=[]
for d in ("zh-my","my-zh"):
 data=[r for r in tr if r["direction"]==d];assert len(data)==1000
 pairs=C.defaultdict(set);total=C.defaultdict(set);target_total=C.defaultdict(set);used=0
 for r in data:
  s,si=anchors(r["source"]);t,ti=anchors(r["target"])
  for n in si.keys()&ti.keys():
   if len(si[n])!=1 or len(ti[n])!=1:continue
   used+=1;sk=keys(s,si[n][0]);tk=keys(t,ti[n][0]);group=r["article"]
   for k in sk:total[k].add(group)
   for k in tk:target_total[k].add(group)
   for a in sk:
    for b in tk:pairs[a,b].add(group)
 tab={}
 for (a,b),g in pairs.items():
  c=len(g);den=len(total[a]);rev=len(target_total[b])
  if c<3 or c/den<.8 or c/rev<.6:continue
  v={"source_side":a[0],"source_context":list(a[1]),"target_side":b[0],"target_context":list(b[1]),"support":c,"dominance":c/den,"reverse":c/rev}
  rank=(len(b[1]),c,c/den,c/rev,b)
  if a not in tab or rank>tab[a][0]:tab[a]=(rank,v)
 lex.extend(dict(direction=d,**v) for _,v in tab.values())
 a=[r for r in panel["rows"] if r["direction"]==d];assert len(a)==100
 def select(s):
  x,by=anchors(s);res=[]
  for n,ix in by.items():
   if len(ix)!=1:continue
   opts=[(len(k[1]),tab[k][0],k,tab[k][1]) for k in keys(x,ix[0]) if k in tab]
   if opts:res.append(dict(number=n,**max(opts,key=lambda z:z[:3])[3]))
  return res
 def test(v,s):
  x,by=anchors(s);n=v["number"];key=tuple(v["target_context"]);side=v["target_side"]
  return {"number_present":n in by,"context_present":any(context(x,i,side,len(key))==key for i in by.get(n,[]))}
 for i,r in enumerate(a):
  pred=out[r["id"]]["text"];m={}
  for label,src in (("matched",r["source"]),("control",a[(i+1)%len(a)]["source"])):
   m[label]=[dict(v,reference=test(v,r["reference"]),output=test(v,pred)) for v in select(src)]
  rows.append({"id":r["id"],"direction":d,"metrics":m})
  z=[v for v in m["matched"] if v["reference"]["context_present"] and not v["output"]["context_present"]]
  if z:reviews.append({"id":r["id"],"source":r["source"],"reference":r["reference"],"output":pred,"candidates":z})
 stats={}
 for label in ("matched","control"):
  z=[r["metrics"][label] for r in rows if r["direction"]==d];v=[e for q in z for e in q]
  stats[label]={"sentences":len(z),"with_candidates":sum(bool(q) for q in z),"candidates":len(v),"reference_number":sum(e["reference"]["number_present"] for e in v),"reference_context":sum(e["reference"]["context_present"] for e in v),"output_number":sum(e["output"]["number_present"] for e in v),"output_context":sum(e["output"]["context_present"] for e in v),"reference_context_output_missing":sum(e["reference"]["context_present"] and not e["output"]["context_present"] for e in v)}
 summary[d]={"unique_numeric_anchor_matches_train":used,"qualified_context_keys":len(tab),"stats":stats}
O.mkdir(mode=0o700)
for name,obj in (("lexicon.json",{"status":"TRAIN_ONLY_NUMBER_ANCHOR_CONTEXT","entries":lex}),("result.json",{"status":"ACTUAL_NUMBER_ANCHOR_MEMORY_NATIVE_DIAGNOSTIC","summary":summary,"rows":rows,"limits":"Unique explicit Unicode decimal digit same-string anchors; adjacent orthographic units only, train group support>=3, forward>=.8 reverse>=.6. No number words, unit conversion or semantic verification; reference occurrence not gold, unrelated source control, no new generation."}),("review.json",reviews)):
 f=O/name
 with f.open("x") as h:json.dump(obj,h,ensure_ascii=False,sort_keys=True,indent=2)
 print(name,sha(f),flush=True)
print("SUMMARY",json.dumps(summary),"REVIEW_ROWS",len(reviews),flush=True)
for r in reviews[:12]:print(json.dumps(r,ensure_ascii=False),flush=True)
