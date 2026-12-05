"""R32 bounded N-gram memory feasibility: frozen corpus train only, held-out dev proxy.
No weight changes; compare global target history with source-conditioned retrieval.
"""
import pathlib as P,json,hashlib,collections as C,math,struct,sys
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-memory-v1";F=R/"r31-scale-training-v1/risk-frozen-v1";DS=F/"dataset-frozen"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
def features(ids):
 return {(n,tuple(ids[i:i+n])) for n in (2,3,4) for i in range(len(ids)-n+1)}
def hist(ids,i,k):
 return tuple(ids[max(0,i-k):i]) if i>=k else (-1,)*(k-i)+tuple(ids[:i])
def table(rows):
 t=C.defaultdict(C.Counter)
 for r in rows:
  ids=r["target_ids"]
  for i,v in enumerate(ids):
   for k in (1,2,3):t[(k,hist(ids,i,k))][v]+=1
 return t
def choose(t,ids,i):
 for k in (3,2,1):
  c=t.get((k,hist(ids,i,k)))
  if c:
   s=sum(c.values());top=max(c.values())
   if s>=3 and top/s>=.5:return k,s,dict(c)
 return None
def prepare():
 from tokenizers import Tokenizer
 ad=rd(F/"admission.json","5510169a59d5748bbd08639d6b3e6fa567da6c2471897bedce9deb03091656c2");assert ad["verdict"]=="ACCEPT_TRAINING_EXECUTION"
 m=rd(DS/"dataset-manifest.json",ad["dataset_manifest_sha256"])
 t=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(t)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(t))
 rows={}
 for split,n in (("train",2000),("dev",400)):
  a=DS/(split+".jsonl");b=DS/(split+"-lineage.jsonl")
  for q in (a,b):assert sha(q)==m["files"][q.name]["sha256"]
  raw=[json.loads(x) for x in a.read_text().splitlines()];lineage=[json.loads(x) for x in b.read_text().splitlines()];assert len(raw)==len(lineage)==n
  out=[]
  for x,y in zip(raw,lineage):
   assert all(x[k]==y[k] for k in x)
   s=x["response_start"];ids=x["input_ids"];assert ids[-1]==120025 and 0<s<len(ids)-1 and len(ids)<=512
   assert hashlib.sha256(y["source"].encode()).hexdigest()==y["source_sha256"]
   out.append(dict(id=x["id"],article=x["article"],direction=x["direction"],domain=y["domain"],source_sha=y["source_sha256"],source_ids=tok.encode(y["source"],add_special_tokens=False).ids,prompt=ids[:s],target_ids=ids[s:-1]))
  rows[split]=out
 for k in ("id","article","source_sha"):assert not ({r[k] for r in rows["train"]}&{r[k] for r in rows["dev"]}),k
 O.mkdir(mode=0o700)
 stats={};selected=[];size={}
 for d in ("zh-my","my-zh"):
  tr=[r for r in rows["train"] if r["direction"]==d];dev=[r for r in rows["dev"] if r["direction"]==d];assert len(tr)==1000 and len(dev)==200
  g=table(tr);f=[features(r["source_ids"]) for r in tr];idx=C.defaultdict(set)
  for j,fs in enumerate(f):
   for key in fs:idx[key].add(j)
  idf={k:math.log((len(tr)+1)/(len(v)+1))+1 for k,v in idx.items()}
  weight=[sum(idf[k] for k in fs) for fs in f]
  size[d]={"target_context_keys":len(g),"target_context_token_entries":sum(len(v) for v in g.values()),"source_ngram_keys":len(idx),"source_postings":sum(map(len,idx.values()))}
  order=sorted(dev,key=lambda r:(len(r["target_ids"]),r["id"]));picked={order[(2*k+1)*len(order)//32]["id"] for k in range(16)}
  s={a:C.Counter() for a in ("global","source")}
  for r in dev:
   q=features(r["source_ids"]);shared=C.Counter();num=C.Counter()
   for key in q:
    for j in idx.get(key,()):shared[j]+=idf[key];num[j]+=1
   qw=sum(idf.get(k,math.log(len(tr)+1)+1) for k in q)
   ranked=sorted(((v/(qw+weight[j]-v),j) for j,v in shared.items() if num[j]>=2 and qw+weight[j]-v>0),key=lambda x:(-x[0],tr[x[1]]["id"]))
   near=[j for v,j in ranked[:8] if v>=.05];local=table([tr[j] for j in near]);ids=r["target_ids"];pred={"global":[],"source":[]}
   for i,v in enumerate(ids):
    for a,tb in (("global",g),("source",local)):
     z=choose(tb,ids,i);s[a]["positions"]+=1
     if z:
      k,n,c=z;p=c.get(v,0)/n;top=sorted(c,key=lambda t:(-c[t],t));s[a]["gated"]+=1;s[a]["target_in_candidates"]+=int(v in c);s[a]["top1"]+=int(v==top[0]);s[a]["top5"]+=int(v in top[:5]);s[a]["target_prob_sum"]+=p;s[a]["history_"+str(k)]+=1
     pred[a].append(z)
   if r["id"] in picked:
    k=min(32,len(ids));assert k>=1
    selected.append(dict(id=r["id"],direction=d,domain=r["domain"],prompt=r["prompt"],forced=ids[:k],neighbor_ids=[tr[j]["id"] for j in near],pred={a:v[:k] for a,v in pred.items()}))
  stats[d]={a:dict(x) for a,x in s.items()}
 assert len(selected)==32
 with (O/"inputs.txt").open("x") as f:
  f.write(str(len(selected))+"\n")
  for r in selected:f.write(f'{len(r["prompt"])} {len(r["forced"])}\n'+" ".join(map(str,r["prompt"]+r["forced"]))+"\n")
 limits="Risk-selected experimental corpus, existing dev not independent quality; frozen train only, exact article/source split. N-gram 2-4 target token order (history1-3), source 2-4 token grams, top8 weighted Jaccard neighbors, >=2 shared grams and >=.05 similarity. Gate support>=3 and max>=.5, fixed mix .15. Byte fallback may inflate Burmese token matches. Gold-prefix diagnostic not actual generation, not deleted-expert causal transfer."
 print("OFFLINE",save(O/"offline.json",{"status":"ACTUAL_NGRAM_HELDOUT_COVERAGE","dataset_manifest_sha256":ad["dataset_manifest_sha256"],"stats":stats,"table_sizes":size,"limits":limits}),json.dumps(stats),json.dumps(size),flush=True)
 print("PLAN",save(O/"plan.json",{"status":"NGRAM_MEMORY_FIXED_PREFIX_PILOT","rows":selected,"dataset_manifest_sha256":ad["dataset_manifest_sha256"],"input_sha256":sha(O/"inputs.txt"),"offline_sha256":sha(O/"offline.json"),"models":{"teacher":"5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619","fusion":"a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"},"limits":limits}),"INPUT",sha(O/"inputs.txt"),"POSITIONS",sum(len(r["forced"]) for r in selected),flush=True)
def path(f,row,width):
 b=f.read_bytes();s=len(row["prompt"]);k=len(row["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,width,0);pos=0;o=24;out=[]
 while True:
  a,=struct.unpack_from("<i",b,o);o+=4
  if a==-1:break
  n,nt=struct.unpack_from("<2i",b,o);o+=8;assert a==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1);pos+=n
  x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4;assert np.isfinite(x).all()
  if s<=pos<s+k:
   z=x-x.max();z=z-np.log(np.exp(z).sum());out.append(z)
 assert pos==s+k and o==len(b) and len(out)==k
 return out
def analyze():
 p=rd(O/"plan.json");assert sha(O/"inputs.txt")==p["input_sha256"];rd(O/"offline.json",p["offline_sha256"])
 allrows=[];files={}
 for i,r in enumerate(p["rows"]):
  a={}
  for m,w in (("teacher",128),("fusion",64)):
   f=O/m/f"{i}-0.bin";files[str(f.relative_to(O))]=sha(f);a[m]=path(f,r,w)
  for j,t in enumerate(r["forced"]):
   lp=a["fusion"][j];tl=a["teacher"][j];tp=np.exp(tl);v={}
   for m in ("baseline","global","source"):
    z=None if m=="baseline" else r["pred"][m][j];q=lp.copy()
    if z:
     k,n,c=z;ids=np.array([int(x) for x in c]);pr=np.array(list(c.values()))/n
     q+=math.log(.85);q[ids]=np.logaddexp(q[ids],np.log(.15*pr))
    v[m]=dict(gated=bool(z),nll=float(-q[t]),kl=float(np.sum(tp*(tl-q))),top1=int(q.argmax()==t),teacher_top1=int(q.argmax()==tl.argmax()))
   allrows.append(dict(id=r["id"],direction=r["direction"],position=j,metrics=v))
 g={}
 for d in ("zh-my","my-zh"):
  for m in ("baseline","global","source"):
   a=[r["metrics"][m] for r in allrows if r["direction"]==d]
   g[d+"/"+m]=dict(positions=len(a),gated=sum(x["gated"] for x in a),**{k:float(np.mean([x[k] for x in a])) for k in ("nll","kl","top1","teacher_top1")})
 print("RESULT",save(O/"result.json",{"status":"ACTUAL_NGRAM_FIXED_PREFIX_INTERPOLATION","plan_sha256":sha(O/"plan.json"),"files":files,"groups":g,"rows":allrows,"limits":p["limits"]+" Teacher Q4 vs MP fusion quantization confound; not a proof of recovery or lossless conversion."}),json.dumps(g),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
