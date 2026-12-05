"""Combine two exact, disjoint shadow-sidecar free-generation cohorts."""
import pathlib as P,json,hashlib,numpy as np
from sacrebleu.metrics import CHRF
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-shadow-free-cumulative-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
paths=[D/f"ngram-shadow-free-v{i}" for i in (1,2)]
expected=["d7f068f94a2e5a2014187e5a4a79b00e33b66952f433bbaa466881cd8754bdb2","778522ac438f608b7b4ff61ee1778fd87d0e7835579a82557479c5159914f006"]
rows=[];files={};seen=set()
for cohort,(p,h) in enumerate(zip(paths,expected),1):
 assert sha(p/"plan.json")==h
 plan=json.loads((p/"plan.json").read_text());assert plan["sidecar_sha256"]=="dbd4d332e159688cb734508dcceba94ec4643eb182692d4a1c8bfeaf2828d0e6" and plan["model_sha256"]=="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
 assert sha(p/"inputs.txt")==plan["input_sha256"]
 q=p/"result.json";x=json.loads(q.read_text());assert x["plan_sha256"]==h and len(x["files"])==64 and len(x["rows"])==16
 if cohort==1:assert sha(q)=="620be69711e2c89f80c06be3e5f3d7e3d9ca10b9aec8c76add03fe768a25dfc2"
 for k,v in x["files"].items():assert sha(p/k)==v
 files[str(q.relative_to(D))]=sha(q)
 for r,s in zip(x["rows"],plan["rows"]):
  assert r["id"]==s["id"] and r["id"] not in seen and r["source"]==s["source"] and r["reference"]==s["reference"]
  seen.add(r["id"]);rows.append(dict(r,cohort=cohort))
metric=CHRF(word_order=2);summary={}
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];assert len(a)==16
 z={}
 for m in range(4):
  k=str(m);v=[r["modes"][k] for r in a];scores=[metric.sentence_score(x["text"],[r["reference"]]).score for r,x in zip(a,v)]
  assert all(abs(s-x["sentence_chrf"])<1e-8 for s,x in zip(scores,v))
  z[k]={"corpus_chrf":metric.corpus_score([x["text"] for x in v],[[r["reference"] for r in a]]).score,"sentence_mean":float(np.mean(scores)),"length_finish":sum(x["finish"]=="length" for x in v),"route_miss":sum(x["route_miss"] for x in v),"raw_tokens":sum(len(x["raw_tokens"]) for x in v),"decode_ms":sum(x["decode_ms"] for x in v),"prefill_ms":sum(x["prefill_ms"] for x in v)}
 rng=np.random.default_rng(127);g=[np.array([i for i,r in enumerate(a) if r["cohort"]==c]) for c in (1,2)];assert all(len(q)==8 for q in g)
 ix=np.concatenate([q[rng.integers(0,len(q),(10000,len(q)))] for q in g],axis=1);comp={}
 for m,n in ((1,0),(2,1),(3,1),(3,2),(3,0)):
  v=np.array([r["modes"][str(m)]["sentence_chrf"]-r["modes"][str(n)]["sentence_chrf"] for r in a]);comp[f"{m}-{n}"]={"paired_mean":float(v.mean()),"ci95":np.quantile(v[ix].mean(1),[.025,.975]).tolist(),"cohort_means":[float(v[q].mean()) for q in g],"win_tie_loss":[int((v>1e-9).sum()),int((abs(v)<=1e-9).sum()),int((v< -1e-9).sum())]}
 summary[d]={"n":len(a),"modes":z,"comparisons":comp}
O.mkdir(mode=0o700);f=O/"result.json"
with f.open("x") as h:json.dump(dict(status="ACTUAL_DISJOINT_CUMULATIVE_FREE_TRANSLATION",source_results=files,summary=summary,rows=rows,limits="32 exposed native200 development sources, 16/direction, two prespecified cohorts with same runtime and sidecar; 128 actual requests. Stratified paired source bootstrap, not independent quality or production performance qualification."),h,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(f),json.dumps(summary),flush=True)
