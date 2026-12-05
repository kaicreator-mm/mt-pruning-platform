"""Cumulative exact two-cohort direction-selected decoder evaluation (no new generation)."""
import pathlib as P,hashlib,json,numpy as np
from sacrebleu.metrics import CHRF
D=P.Path.home()/".cache/mt-pruning/r32-capability-recovery-v2"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
pins=[("ngram-shadow-layer-decode-v1","770cf3516e5126e98b17f0d1fdffb5bf58db3de44af60a0f3e7f7aa336b5119d",50),("ngram-shadow-direction-decode-v1","6ec845a23787d5c08cc4997f6eee71d82b2e30bb47158e3017079b68b9c4cc01",32)]
rows=[];metric=CHRF(word_order=2)
for i,(folder,h,n) in enumerate(pins):
 p=D/folder/"result.json";assert sha(p)==h;x=json.loads(p.read_text());assert len(x["files"])==n
 for k,v in x["files"].items():assert sha(p.parent/k)==v
 if i==0:assert x["witness_exact"]
 for r in x["rows"]:
  a=r["modes"]["4" if i==0 else "observe"];b=r["modes"][("6" if r["direction"]=="zh-my" else "7") if i==0 else "selected"]
  rows.append(dict(id=r["id"],direction=r["direction"],cohort=i,source_sha256=hashlib.sha256(r["source"].encode()).hexdigest(),reference=r["reference"],observe=a,selected=b))
assert len(rows)==32 and len({r["id"] for r in rows})==32 and len({r["source_sha256"] for r in rows})==32
summary={}
for d in ("zh-my","my-zh"):
 a=[r for r in rows if r["direction"]==d];assert len(a)==16
 z={}
 for k in ("observe","selected"):
  v=[r[k] for r in a];z[k]={"corpus":metric.corpus_score([r["text"] for r in v],[[r["reference"] for r in a]]).score,"mean":float(np.mean([r["sentence_chrf"] for r in v])),"length":sum(r["finish"]=="length" for r in v)}
 q=np.array([r["selected"]["sentence_chrf"]-r["observe"]["sentence_chrf"] for r in a])
 changed=[r for r in a if r["selected"]["raw_tokens"]!=r["observe"]["raw_tokens"]]
 rng=np.random.default_rng(127);ix=np.concatenate([rng.choice(np.where(np.array([r["cohort"] for r in a])==i)[0],size=(10000,8),replace=True) for i in range(2)],axis=1)
 summary[d]={"modes":z,"paired_mean":float(q.mean()),"stratified_ci95":np.quantile(q[ix].mean(1),[.025,.975]).tolist(),"changed":len(changed),"improved":int((q>1e-9).sum()),"regressed":int((q< -1e-9).sum()),"unchanged_score":int((abs(q)<=1e-9).sum())}
out=D/"ngram-shadow-direction-cumulative-v1.json"
with out.open("x") as f:json.dump(dict(status="ACTUAL_TWO_COHORT_DIRECTION_CUMULATIVE",pins=pins,summary=summary,rows=rows,limits="First cohort used to select layers, second confirms; combined descriptive, not independent confirmation. Both dev cohorts, 16/dir; no new generation. Corpus chrF recomputed from actual texts, bootstrap stratified by cohort."),f,sort_keys=True,ensure_ascii=False,indent=2)
print("RESULT",sha(out),json.dumps(summary),flush=True)
