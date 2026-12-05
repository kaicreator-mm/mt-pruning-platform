"""Source phrase-conditioned target continuation on exact historical logits.
Train-only Unicode source keys and complete Unicode target prefixes; no prompt changes.
"""
import pathlib as P,json,hashlib,collections as C,math,struct,functools,unicodedata as U
import numpy as np
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";M=D/"ngram-memory-v1";O=D/"ngram-phrase-bias-v1";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
man=rd(F/"dataset-manifest.json","b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d")
data={}
for s,n in (("train",2000),("dev",400)):
 p=F/(s+"-lineage.jsonl");assert sha(p)==man["files"][p.name]["sha256"]
 data[s]=[json.loads(a) for a in p.read_text().splitlines()];assert len(data[s])==n
for k in ("id","article","source_sha256"):assert not ({r[k] for r in data["train"]}&{r[k] for r in data["dev"]})
p=rd(M/"plan.json","d143d052eb6f191d4eff05b2a290b127d12975ae5763a13687d312750a53bddc")
old=rd(M/"result.json","b6e7df3f3500961686abd41ab0056a8ad8d41fd1c381f8700d36cf64a741c3dc");assert old["plan_sha256"]==sha(M/"plan.json")
q=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(q)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(q))
def grams(text,d):
 s=" ".join(U.normalize("NFC",text).casefold().split())
 lens=(2,3,4) if d=="zh-my" else (3,4,5,6)
 return {s[i:i+n] for n in lens for i in range(len(s)-n+1) if sum(c.isalpha() or c.isdigit() for c in s[i:i+n])>=2}
@functools.lru_cache(maxsize=300000)
def valid(k):
 s=tok.decode(list(k),skip_special_tokens=False)
 # Reject incomplete byte fallback and special tokens; require a complete letter.
 return "\ufffd" not in s and any(c.isalpha() for c in s) and len(s.strip())<=12 and all(t<120000 for t in k)
def keys(h):
 return [tuple(h[-n:]) for n in range(min(6,len(h)),0,-1) if valid(tuple(h[-n:]))]
def path(f,row,width):
 assert sha(f)==old["files"][str(f.relative_to(M))]
 b=f.read_bytes();s=len(row["prompt"]);k=len(row["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,width,0);pos=0;o=24;out=[]
 while True:
  a,=struct.unpack_from("<i",b,o);o+=4
  if a==-1:break
  n,nt=struct.unpack_from("<2i",b,o);o+=8;assert a==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1);pos+=n
  x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4;assert np.isfinite(x).all()
  if s<=pos<s+k:
   z=x-x.max();out.append(z-np.log(np.exp(z).sum()))
 assert pos==s+k and o==len(b) and len(out)==k
 return out
dev={r["id"]:r for r in data["dev"]};rows=[];stats={};O.mkdir(mode=0o700)
for d in ("zh-my","my-zh"):
 tr=[r for r in data["train"] if r["direction"]==d];assert len(tr)==1000
 pp=[(i,r) for i,r in enumerate(p["rows"]) if r["direction"]==d];assert len(pp)==16
 # Source-conditioned association is sentence-level, not word alignment.
 S=C.defaultdict(set);T=C.defaultdict(dict)
 for i,r in enumerate(tr):
  for g in grams(r["source"],d):S[g].add(i)
  ids=r["input_ids"][r["response_start"]:-1]
  for j,t in enumerate(ids):
   for h in keys(ids[:j]):
    T[h].setdefault(i,set()).add(t)
 S={g:x for g,x in S.items() if 3<=len(x)<=50}
 def candidates(src,hist):
  gs=grams(src,d)&S.keys()
  for h in keys(hist):
   by=T.get(h,{});globalc=C.Counter(t for ts in by.values() for t in ts);total=sum(globalc.values())
   if not total:continue
   cs=[]
   for g in gs:
    hits=S[g]&by.keys()
    if len(hits)<3:continue
    cc=C.Counter(t for i in hits for t in by[i]);n=sum(cc.values())
    for t,c in cc.items():
     pg=c/n;lift=pg/(globalc[t]/total)
     if c>=3 and pg>=.75 and lift>=2:
      cs.append((c,pg,lift,len(g),g,t))
   if cs:return max(cs,key=lambda z:(z[0],z[1],z[2],z[3],z[4],-z[5]))
  return None
 for i,r in pp:
  v=dev[r["id"]];assert v["input_ids"][:v["response_start"]]==r["prompt"] and v["input_ids"][v["response_start"]:v["response_start"]+len(r["forced"])]==r["forced"]
  qid=pp[(next(j for j,(k,_) in enumerate(pp) if k==i)+1)%len(pp)][1]["id"]
  control=dev[qid]["source"];assert control!=v["source"]
  f=path(M/"fusion"/f"{i}-0.bin",r,64);t=path(M/"teacher"/f"{i}-0.bin",r,128)
  for j,target in enumerate(r["forced"]):
   lp=f[j];tl=t[j];tp=np.exp(tl);top=np.argsort(-lp,kind="stable")[:8];base=int(top[0]);rr={}
   for name,src in (("baseline",None),("matched",v["source"]),("unrelated",control)):
    c=candidates(src,r["forced"][:j]) if src is not None else None
    gated=False;z=lp.copy();candidate=None
    if c:
     candidate=int(c[-1])
     # Fixed conservative boost, only plausible non-top1 candidate at an uncertain point.
     if candidate!=base and candidate in top and np.exp(lp[candidate])>=.01 and np.exp(lp[base])<=.65:
      z[candidate]+=math.log(1.5);z-=np.log(np.exp(z).sum());gated=True
    rr[name]={"association":c is not None,"gated":gated,"candidate":candidate,"top_changed":int(z.argmax())!=base,"nll":float(-z[target]),"kl":float(np.sum(tp*(tl-z))),"top1":int(z.argmax()==target),"teacher_top1":int(z.argmax()==tl.argmax())}
   rows.append({"id":r["id"],"direction":d,"position":j,"metrics":rr})
 stats[d]={"source_keys":len(S),"complete_prefix_keys":len(T)}
 print("DIRECTION",d,stats[d],flush=True)
summary={}
for d in ("zh-my","my-zh"):
 for m in ("baseline","matched","unrelated"):
  a=[r["metrics"][m] for r in rows if r["direction"]==d]
  summary[d+"/"+m]={"positions":len(a),**{k:sum(x[k] for x in a) for k in ("association","gated","top_changed")},**{k:float(np.mean([x[k] for x in a])) for k in ("nll","kl","top1","teacher_top1")}}
assert len(rows)==804
print("RESULT",save(O/"result.json",{"status":"ACTUAL_SOURCE_PHRASE_ASSOCIATION_LOCAL_BIAS_REPLAY","source_logit_result_sha256":sha(M/"result.json"),"dataset_manifest_sha256":sha(F/"dataset-manifest.json"),"summary":summary,"table_stats":stats,"rows":rows,"limits":"Sentence-level association not word alignment; fixed Unicode source grams and complete decoded target history; source and control keys built only from training data. Control is next dev source in direction; original prompt/logits unchanged, no free generation. Fixed boost1.5, not tuned, no teacher labels used in choice. Exposed dev reference prefixes; rare gate can make aggregate differences inconclusive. Q4 teacher vs MP student."}),json.dumps(summary),flush=True)
