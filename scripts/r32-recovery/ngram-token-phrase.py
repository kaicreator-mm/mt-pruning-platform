"""R32 external M3c: train-only bidirectional statistical alignment and phrase memory.
Units are Unicode graphemes (not linguistic words). Source-only candidate selection;
dev references used only to measure occurrence, not to build or tune table.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U,math
import numpy as np
import regex,struct
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";A=D/"ngram-aligned-phrase-v1";O=D/"ngram-token-phrase-v1";M=D/"ngram-memory-v1";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen"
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
# Reuse fixed algorithm; retain actual aligned target span instead of only phrase types.
def spans(a,b,links):
 smap=C.defaultdict(set);tmap=C.defaultdict(set)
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
   if x!=y and content(x) and content(y):yield x,y,u,v
man=rd(F/"dataset-manifest.json","b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d")
p=F/"train-lineage.jsonl";assert sha(p)==man["files"][p.name]["sha256"];tr=[json.loads(x) for x in p.read_text().splitlines()];assert len(tr)==2000
a=rd(A/"result.json","0cde56ddd38cc845e9d8d14380270b458a5c0e5965622d169cfcbd2fffe39c61");lex=rd(A/"lexicon.json","ad294bd878069388ca637e3a8448cf6598f1bf6a59cbe131232e48a37b10dd99");assert a["lexicon_sha256"]==sha(A/"lexicon.json")
tokp=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(tokp)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(tokp))
O.mkdir(mode=0o700);table={};stats={}
for d in ("zh-my","my-zh"):
 r=[x for x in tr if x["direction"]==d];pairs=[(units(x["source"]),units(x["target"])) for x in r];f,_=alignfit(pairs);g,_=alignfit([(b,a) for a,b in pairs])
 qualified={tuple(x["source"]):tuple(x["target"]) for x in lex["entries"] if x["direction"]==d};counts=C.defaultdict(C.Counter);diag=C.Counter()
 for row,(x,y),l,rr in zip(r,pairs,f,g):
  target=row["target"];enc=tok.encode(target,add_special_tokens=False);assert enc.ids==row["input_ids"][row["response_start"]:-1] and tok.decode(enc.ids,skip_special_tokens=False)==target
  if U.normalize("NFC",target)!=target:diag["non_nfc"]+=1;continue
  u=[(m.group().casefold(),m.start(),m.end()) for m in regex.finditer(r"[A-Za-z0-9]+(?:[.,][0-9]+)*|\X",target) if not m.group().isspace()];assert tuple(a[0] for a in u)==y
  seen=set()
  for s,t,lo,hi in spans(x,y,sym(l,rr)):
   if qualified.get(s)!=t:continue
   diag["aligned_occurrences"]+=1;start,end=u[lo][1],u[hi-1][2]
   ix=[i for i,(a,b) in enumerate(enc.offsets) if b>start and a<end]
   if not ix or ix!=list(range(ix[0],ix[-1]+1)):continue
   aa=min(enc.offsets[i][0] for i in ix);bb=max(enc.offsets[i][1] for i in ix)
   if (aa<start and target[aa:start].strip()) or (bb>end and target[end:bb].strip()):continue
   v=tuple(enc.ids[i] for i in ix);txt=tok.decode(list(v),skip_special_tokens=False)
   if "\ufffd" in txt or units(txt)!=t or not v or any(i>=120000 for i in v):continue
   diag["exact_token_boundary"]+=1;seen.add((s,t,v))
  for s,t,v in seen:counts[(s,t)][v]+=1
 for (s,t),cc in counts.items():
  # All realizations supported by >=3 distinct training sentences.
  vv=[{"tokens":list(v),"support":n} for v,n in sorted(cc.items(),key=lambda x:(-x[1],x[0])) if n>=3]
  if vv:table[d,s,t]=vv
 stats[d]={**diag,"qualified_phrase_keys":len(qualified),"realized_keys":sum(k[0]==d for k in table),"realizations":sum(len(v) for k,v in table.items() if k[0]==d)}
 print("TABLE",d,json.dumps(stats[d]),flush=True)
entries=[{"direction":d,"source":list(s),"target":list(t),"realizations":v} for (d,s,t),v in sorted(table.items())]
th=save(O/"token-lexicon.json",{"status":"ACTUAL_EXACT_ALIGNED_TOKEN_REALIZATIONS","alignment_sha256":sha(A/"result.json"),"entries":entries,"stats":stats})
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
rows=[]
for i,r in enumerate(p["rows"]):
 a=byid[r["id"]];assert a["direction"]==r["direction"];f=path(M/"fusion"/f"{i}-0.bin",r,64);t=path(M/"teacher"/f"{i}-0.bin",r,128)
 for j,target in enumerate(r["forced"]):
  lp=f[j];tl=t[j];tp=np.exp(tl);top=np.argsort(-lp,kind="stable")[:8];base=int(top[0]);h=r["forced"][:j];v={}
  for name in ("baseline","matched","unrelated"):
   cs=[];pref=0
   if name!="baseline":
    for e in a["metrics"][name]["candidates"]:
     for entry in table.get((r["direction"],tuple(e["source"]),tuple(e["target"])),[]):
      seq=entry["tokens"]
      for n in range(min(len(h),len(seq)-1),0,-1):
       if h[-n:]!=seq[:n]:continue
       # Require at least one decoded alphabetic character before relying on
       # raw partial-byte suffix. Incomplete continuation token is allowed.
       txt=tok.decode(seq[:n],skip_special_tokens=False).replace("\ufffd","")
       if not any(c.isalpha() for c in txt):continue
       pref+=1;k=seq[n]
       if k in top:cs.append((n,entry["support"],e["dominance"],float(lp[k]),-k))
       break
   q=lp.copy();gated=False;candidate=None
   if cs:
    candidate=-max(cs)[-1]
    if candidate!=base and math.exp(lp[candidate])>=.01 and math.exp(lp[base])<=.65:
     q[candidate]+=math.log(1.5);q-=np.log(np.exp(q).sum());gated=True
   v[name]={"prefix_match":pref>0,"candidate_match":bool(cs),"gated":gated,"candidate":candidate,"top_changed":int(q.argmax())!=base,"nll":float(-q[target]),"kl":float(np.sum(tp*(tl-q))),"top1":int(q.argmax()==target),"teacher_top1":int(q.argmax()==tl.argmax())}
  rows.append({"id":r["id"],"direction":r["direction"],"position":j,"metrics":v})
assert len(rows)==804
summary={}
for d in ("zh-my","my-zh"):
 for m in ("baseline","matched","unrelated"):
  a=[r["metrics"][m] for r in rows if r["direction"]==d]
  summary[d+"/"+m]={"positions":len(a),**{k:sum(x[k] for x in a) for k in ("prefix_match","candidate_match","gated","top_changed")},**{k:float(np.mean([x[k] for x in a])) for k in ("nll","kl","top1","teacher_top1")}}
print("RESULT",save(O/"result.json",{"status":"ACTUAL_ALIGNED_RAW_TOKEN_PHRASE_CONTINUATION","token_lexicon_sha256":th,"source_logit_result_sha256":sha(M/"result.json"),"table_stats":stats,"summary":summary,"rows":rows,"limits":"Exact actual aligned training target spans and tokenizer offsets, no lexical realizations derived from dev. Require >=3 training sentence support; no partial byte-only prefix. Causal previous raw tokens, future candidate from memory. Original source-selected phrase list, fixed gate and boost, same historical gold-prefix logits. Not free generation or word alignment gold; no phrase initiation."}),"LEXICON",th,json.dumps(summary),flush=True)
