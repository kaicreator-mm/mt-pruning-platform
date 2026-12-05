"""R32 T06 next wave: disjoint historical train-source candidate rollout, not labels."""
import pathlib as P,json,hashlib,collections as C,unicodedata as U,sys,re
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"boundary-candidates-v2"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.open()))
def norm(s):return "".join(c for c in U.normalize("NFKC",s).casefold() if not c.isspace() and not U.category(c).startswith("P"))
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
 return sha(p)
train=R/"r30-distill-v3/data/train.jsonl";panel=R/"r30-distill-v3/panels/alt-train480.json";journal=R/"r30-teacher-alt480-v1/K128q4/runs.jsonl"
old=D/"teacher-cache-v1/plan.json";corpus=R/"run-d01b-r19/corpus/corpus.jsonl";native=R/"r31-k64-small-v1/flores-zhmy200.json"
for p,h in [(train,"4c4662bfd643c529f812a4d81906bd7fe0ab071b985297ed3ce80c6d7f843d2e"),(panel,"304ec85ec33dea3007854234beda3862085d4ca6ce92b10aa15e739c368c2f5e"),(journal,"7b18c9c7c971e5a25bf636b18fb8642095f4b0f3cb71d9843c7367b39c26f238"),(old,"31a730159ee65e1c23a574e704f0c3610b932d6ae868169d8ee36c7a3a0a3123"),(corpus,"9caa788d82dea867889bdac6e62c0f1a3ff1b6d4b3ccd7cad19ba74c5a98a0c4"),(native,"2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")]:assert sha(p)==h,str(p)
by={r["id"]:r for r in read(panel)["rows"]};j={r["id"]:r for r in rows(journal) if not r["repeat"]}
prior=read(old)["rows"];used={r["article"] for r in prior};used|={r["article"] for name in ("dev-alt.jsonl","dev-teacher.jsonl") for r in rows(train.parent/name)}
protected={norm(r[k]) for r in rows(corpus)+read(native)["rows"] for k in ("source","reference")}
protected|={norm(by[r["id"]][k]) for r in prior for k in ("source","reference")}
protected|={norm(j[r["id"]]["text"]) for r in prior}
# Conservative exact and near-text guard against the protected corpus and previous R32 inputs.
def grams(s):return {s[i:i+3] for i in range(max(0,len(s)-2))}
def near(x):
 if x in protected:return True
 if len(x)<8:return False
 a=grams(x)
 for y,b in protected_grams:
  if min(len(x),len(y))<.7*max(len(x),len(y)):continue
  if len(a&b)/max(1,len(a|b))>=.8:return True
 return False
protected_grams=[(x,grams(x)) for x in protected if len(x)>=8]
pool=C.defaultdict(list)
for r in rows(train):
 d=r["direction"]
 if d not in ("zh-my","my-zh") or r["article"] in used:continue
 q=by[r["id"]];t=j[r["id"]];s=r["response_start"];ids=r["input_ids"]
 assert q["split"]=="train" and q["article"]==r["article"] and q["direction"]==d==t["direction"]
 assert t["model_sha256"]=="5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"
 assert ids==q["prompt_ids"]+t["raw_tokens"] and s==len(q["prompt_ids"]) and t["finish"]=="eos" and ids[-1]==120025
 if not 0<s<len(ids)<=320 or len(ids)-s<5:continue
 if any(near(norm(x)) for x in (q["source"],q["reference"],t["text"])):continue
 risk="numeric" if any(c.isdecimal() for c in q["source"]) else "other"
 pool[d,risk].append((r,q,t))
out=[];manifest=[]
for d in ("zh-my","my-zh"):
 for risk in ("numeric","other"):
  a=sorted(pool[d,risk],key=lambda x:(len(x[0]["input_ids"])-x[0]["response_start"],x[0]["id"]))
  assert len(a)>=6,(d,risk,len(a))
  for k in range(6):
   lo=k*len(a)//6;hi=(k+1)*len(a)//6
   b=sorted(a[lo:hi],key=lambda x:hashlib.sha256(("r32-boundary-127:"+x[0]["id"]).encode()).hexdigest())
   candidates=[(r,q,t) for r,q,t in b if r["article"] not in used]
   if not candidates:candidates=[(r,q,t) for r,q,t in a if r["article"] not in used]
   assert candidates,(d,risk,k)
   r,q,t=candidates[0];used.add(r["article"]);out.append(q)
   manifest.append(dict(id=r["id"],direction=d,risk=risk,article=r["article"],source_sha256=hashlib.sha256(q["source"].encode()).hexdigest(),teacher_text_sha256=hashlib.sha256(t["text"].encode()).hexdigest(),teacher_response_tokens=len(t["raw_tokens"]),state="PENDING_SOURCE_SEMANTIC_REVIEW"))
assert len(out)==24 and len({r["article"] for r in manifest})==24
O.mkdir(mode=0o700)
ph=save(O/"panel.json",{"status":"TRAIN_SOURCE_ONLY_BOUNDARY_CANDIDATE_ROLLOUT","rows":out})
print("CANDIDATE_PANEL",ph,flush=True)
print("CANDIDATE_PLAN",save(O/"plan.json",{"status":"PENDING_ROLLOUT_AND_SOURCE_REVIEW_NOT_TRAINING","panel_sha256":ph,"source_train_sha256":sha(train),"source_teacher_journal_sha256":sha(journal),"excluded_prior_cache_sha256":sha(old),"protected_corpus_sha256":sha(corpus),"native200_sha256":sha(native),"rows":manifest,"limits":"24 historical train sources, distinct articles, separate from prior R32 32 and R19/native200 normalized exact and guarded trigram overlap. Risk categories and length stratification not quality labels; no claim of independent test or semantic near-duplicate exclusion. Historical R30 teacher outputs available but not automatically correct."}),flush=True)
print("POOL",{str(k):len(v) for k,v in pool.items()},flush=True)
