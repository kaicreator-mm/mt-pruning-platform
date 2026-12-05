"""R32 external memory M3a: source Unicode n-gram retrieval, example context control.
No reference-dependent selection; no memory extracted from native200/dev.
"""
import pathlib as P,json,hashlib,collections as C,math,unicodedata as U
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-context-v1";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
def grams(s):
 # Unicode characters, not UTF-8 byte tokens. Preserve punctuation and spaces.
 s=" ".join(U.normalize("NFC",s).casefold().split())
 return {(n,s[i:i+n]) for n in (2,3,4) for i in range(len(s)-n+1) if any(c.isalnum() for c in s[i:i+n])}
m=rd(F/"dataset-manifest.json","b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d")
trp=F/"train-lineage.jsonl";assert sha(trp)==m["files"][trp.name]["sha256"]
tr=[json.loads(x) for x in trp.read_text().splitlines()];assert len(tr)==2000
p=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")
q=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json";assert sha(q)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(q))
O.mkdir(mode=0o700);rows={a:[] for a in ("retrieved","control")};sel=[];stats={}
for d in ("zh-my","my-zh"):
 t=[r for r in tr if r["direction"]==d];assert len(t)==1000
 f=[grams(r["source"]) for r in t];idx=C.defaultdict(set)
 for j,g in enumerate(f):
  for k in g:idx[k].add(j)
 idf={k:math.log((len(t)+1)/(len(v)+1))+1 for k,v in idx.items()};w=[sum(idf[k] for k in g) for g in f];cand=[]
 for r in p["rows"]:
  if r["direction"]!=d:continue
  g=grams(r["source"]);qw=sum(idf.get(k,math.log(len(t)+1)+1) for k in g);s=C.Counter();n=C.Counter()
  for k in g:
   for j in idx.get(k,()):s[j]+=idf[k];n[j]+=1
  ranked=sorted(((v/max(qw+w[j]-v,1e-9),j) for j,v in s.items() if n[j]>=3),key=lambda x:(-x[0],t[x[1]]["id"]))
  if not ranked:continue
  v,j=ranked[0]
  if not .025<=v<=.65:continue
  # explicit near duplicate guard, independent of target or score.
  if t[j]["source_sha256"]==hashlib.sha256(r["source"].encode()).hexdigest():continue
  # Same direction, similar example length; no matching source grams for negative control if possible.
  a=t[j];length=len(a["input_ids"])-a["response_start"]+len(tok.encode(a["source"],add_special_tokens=False).ids)
  pool=[k for k,b in enumerate(t) if k!=j and not (f[k]&g) and b["article"]!=a["article"]]
  if not pool:continue
  k=min(pool,key=lambda k:(abs(len(t[k]["input_ids"])-t[k]["response_start"]+len(tok.encode(t[k]["source"],add_special_tokens=False).ids)-length),hashlib.sha256((r["id"]+t[k]["id"]).encode()).hexdigest()))
  cand.append((v,r,a,t[k]))
 cand.sort(key=lambda x:(-x[0],x[1]["id"]));stats[d]={"eligible":len(cand),"selected":min(16,len(cand))}
 for v,r,a,b in cand[:16]:
  old=r["prompt_ids"];assert old[:12][-1]==120006 and old[-3:]==[120007,120029,120030]
  # Insert a single bilingual example after the user marker, preserving exact original request suffix.
  for arm,ex in (("retrieved",a),("control",b)):
   prefix=("参考以下翻译示例，仅供术语和表达参考，不要翻译或复述示例。\n源文：" +ex["source"]+"\n译文："+ex["target"]+"\n\n") if d=="zh-my" else ("Reference translation example for terminology and expression only. Do not translate or repeat the example.\nSource: "+ex["source"]+"\nTranslation: "+ex["target"]+"\n\n")
   ins=tok.encode(prefix,add_special_tokens=False).ids;assert all(k<120000 for k in ins)
   ids=old[:12]+ins+old[12:];assert len(ids)<1000
   rows[arm].append(dict(r,prompt_ids=ids))
  sel.append(dict(id=r["id"],direction=d,similarity=v,retrieved_id=a["id"],control_id=b["id"],retrieved_source_sha=a["source_sha256"],control_source_sha=b["source_sha256"],original_prompt_tokens=len(old),retrieved_added=len(rows["retrieved"][-1]["prompt_ids"])-len(old),control_added=len(rows["control"][-1]["prompt_ids"])-len(old)))
assert len(sel)>=12 and all(stats[d]["selected"]>=6 for d in stats)
for arm,a in rows.items():
 print("PANEL",arm,save(O/(arm+".json"),dict(rows=a,selection="Source-only Unicode ngram weighted Jaccard; disjoint train-only references; same original native source; contextual prompt not logit interpolation",source_native_sha256=sha(R/"r31-k64-small-v1/flores-zhmy200.json"))),len(a),flush=True)
print("SELECTION",save(O/"selection.json",dict(status="SOURCE_ONLY_MATCHED_CONTEXT_EXAMPLE_PILOT",rows=sel,stats=stats,limits="Exposed native200 subset, source-only high overlap selection; examples from frozen train only. Related source example vs length-matched unrelated example and original historical fusion. Context changes prompt and not direct expert transfer. Not an independent quality panel.")),json.dumps(stats),flush=True)
