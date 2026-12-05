"""R32 targeted-fact and fit-disjoint transfer probe, not a release test.
Reuse exact base free-rollout outputs; do not re-run base or use diagnostic outputs as labels.
"""
import pathlib as P,json,hashlib,statistics as S,sys,collections as C
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";W=D/"boundary-weighted-pilot-v1";O=D/"boundary-fact-probe-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def check(p,h):assert sha(p)==h,str(p)
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
def prepare():
 check(W/"plan.json","095d91bc25873bdbb1da14f435bc5f6ca1f2c7b93097d50d699ca8d5b59a0182")
 check(W/"complete.json","49f6be31aa934b142108d95f77503cd3243fd287ff8e4e6deca851ae65ba7c05")
 p=read(W/"plan.json");c=read(W/"complete.json");assert c["plan_sha256"]==sha(W/"plan.json")
 rows={r["id"]:r for r in p["rows"]["train"]}
 # The original source data, not an automatically approved translation reference.
 pan=R/"r30-distill-v3/panels/alt-train480.json";check(pan,"304ec85ec33dea3007854234beda3862085d4ca6ce92b10aa15e739c368c2f5e")
 src={r["id"]:r for r in read(pan)["rows"]}
 journals=[(R/"r32-student-prefix-rollout-v1/base/runs.jsonl","8dacd890fd6e43be5361cf984f605e362220456abe0a8f5ca7d46302b2ebffab"),(R/"r32-boundary-rollout-v2/base/runs.jsonl","95ab7399c36c7246e63e486285a12382a863588194db623cd10e415cbe98d78b")]
 base={}
 for j,h in journals:
  check(j,h)
  for r in map(json.loads,j.open()):
   if not r["repeat"]:
    assert r["model_sha256"]=="de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d"
    assert r["id"] not in base;base[r["id"]]=r
 cases={
 "12212.17628":"July 11; 550 bodies identified and ready for burial",
 "82106.8945":"October 6 Saturday; three days",
 "78929.17693":"lead, not steel; 10 micrograms/dL",
 "66363.9414":"rhino, not buffalo; sniffing camera and equipment",
 "441735.5181":"189 US citizens among the dead",
 "202041.12825":"66 years old; family difficulties and retirement",
 "73440.1405":"360 degrees, not 320",
 "9058.8162":"18th century, not 19th; actual source controls over conflicting reference",
 "52431.7530":"Sunday and following week; uncertainty about electricity restoration",
 "103550.11899":"teacher union general secretary, age 56, sudden heart disease",
 "78025.12969":"Thursday; 11-year-old twin brothers and knife injuries",
 "47532.12549":"17 oil-company employees",
 "110197.3051":"iron chain and post; bicycle",
 "54466.12756":"complete source-faithful death report; no genuine repeated loop or truncation"
 }
 train_ids={i for i,r in rows.items() if r["kind"]=="targeted"};assert len(train_ids)==8
 fit_articles={r["article"] for r in p["rows"]["train"]+p["rows"]["holdout"]}
 rr=[];manifest=[]
 for k,fact in cases.items():
  i="t:SNT."+k;r=src[i];b=base[i];assert r["split"]=="train" and r["direction"]==b["direction"]
  scope="trained_target" if i in train_ids else "fit_disjoint_transfer"
  if scope=="fit_disjoint_transfer":assert r["article"] not in fit_articles and i not in rows
  rr.append(dict(id=i,direction=r["direction"],prompt_ids=r["prompt_ids"],source=r["source"],reference="",split="diagnostic"))
  manifest.append(dict(id=i,scope=scope,direction=r["direction"],article=r["article"],fact=fact,source=r["source"],base_text=b["text"],base_finish=b["finish"],base_tokens=b["raw_tokens"]))
 assert C.Counter(r["scope"] for r in manifest)=={"trained_target":8,"fit_disjoint_transfer":6}
 assert len({r["article"] for r in manifest})==14
 # Matched training-log analysis: same batch and pre-update measurements, not post-training eval.
 logs={}
 for n,a in c["arms"].items():
  f=W/n/"steps.jsonl";check(f,a["steps_sha256"]);logs[n]=list(map(json.loads,f.open()))
  assert len(logs[n])==12
 u,v=logs["ce"],logs["boundary_ce"]
 for k,(a,b) in enumerate(zip(u,v),1):
  assert a["step"]==b["step"]==k and a["ids"]==b["ids"]==p["schedule"][k-1]
  assert a["lr"]==b["lr"]
  for d in ("zh-my","my-zh"):
   x,y=a["directions"][d],b["directions"][d]
   assert x["tokens"]==y["tokens"] and x["focus_tokens"]==y["focus_tokens"]
   assert x["weighted_denominator"]==x["tokens"] and y["weighted_denominator"]==y["tokens"]+2*y["focus_tokens"]
   if k==1:assert abs(x["ce"]-y["ce"])<1e-6 and abs(x["focus_ce"]-y["focus_ce"])<1e-6
 summary={}
 for d in ("zh-my","my-zh"):
  xs=[a["directions"][d] for a in u];ys=[a["directions"][d] for a in v]
  n=sum(x["tokens"] for x in xs);f=sum(x["focus_tokens"] for x in xs)
  # Last three steps constitute one identical final exposure epoch, before updates.
  def stats(a):
   q=[z["directions"][d] for z in a[-3:]];return {"ce":sum(z["ce"]*z["tokens"] for z in q)/sum(z["tokens"] for z in q),"focus_ce":sum(z["focus_ce"]*z["focus_tokens"] for z in q)/sum(z["focus_tokens"] for z in q)}
  summary[d]={"token_exposures":n,"focus_exposures":f,"pooled_uniform_focus_fraction":f/n,"pooled_weighted_focus_fraction":3*f/(n+2*f),"mean_step_uniform_focus_fraction":S.mean(x["focus_tokens"]/x["tokens"] for x in xs),"mean_step_weighted_focus_fraction":S.mean(3*x["focus_tokens"]/x["weighted_denominator"] for x in ys),"ce_last_epoch_preupdate":stats(u),"weighted_last_epoch_preupdate":stats(v)}
 O.mkdir(mode=0o700)
 ph=save(O/"panel.json",{"status":"FACT_PROBE_NO_REFERENCE_SCORE","rows":rr})
 print("PANEL",ph,flush=True)
 print("PLAN",save(O/"plan.json",{"status":"BOUNDED_FACT_PROBE_NOT_RELEASE","panel_sha256":ph,"training_plan_sha256":sha(W/"plan.json"),"base_journals":{str(j.relative_to(R)):h for j,h in journals},"rows":manifest,"limits":"8 trained target rows test retention/recovery, 6 fit-disjoint historical known error rows test limited transfer; not independent release or representative error rate. No training or model updates. Compare full free generation and source-verified fact, not text marker alone. Base outputs reused from exact prior native greedy runs."}),flush=True)
 print("LOG_ANALYSIS",save(O/"training-log-analysis.json",{"status":"MATCHED_PREUPDATE_LOG_ANALYSIS","source_complete_sha256":sha(W/"complete.json"),"directions":summary,"gradient_norms":{n:{"median":S.median(r["grad_norm"] for r in a),"clipped_steps":sum(r["grad_norm"]>1 for r in a)} for n,a in logs.items()},"limits":"Pooled fractions summarize token exposures; mean-step fractions describe actual normalized coefficient mass averaged across steps, not measured gradient contributions; final-epoch pre-update losses are training diagnostics, not checkpoint holdout or deployment."}),json.dumps(summary),flush=True)
def pack():
 p=read(O/"plan.json");assert sha(O/"panel.json")==p["panel_sha256"]
 E=R/"r32-boundary-fact-probe-v1";a=read(E/"admission.json");c=read(E/"complete.json");assert a["panel_sha256"]==p["panel_sha256"] and c["requests"]==32 and sha(E/"result.json")==c["result_sha256"]
 out={r["id"]:dict(r) for r in p["rows"]};files={}
 for m in a["models"]:
  n=m["name"];j=E/n/"runs.jsonl";check(j,read(j.parent/"complete.json")["journal_sha256"]);rs=list(map(json.loads,j.open()));u={r["id"]:r for r in rs if not r["repeat"]};assert len(rs)==16 and set(u)==set(out)
  assert all(r["model_sha256"]==m["sha256"] for r in rs) and all(r["raw_tokens"]==u[r["id"]]["raw_tokens"] for r in rs if r["repeat"])
  files[n]=sha(j)
  for i,r in u.items():out[i][n]={"text":r["text"],"finish":r["finish"],"raw_tokens":r["raw_tokens"]}
 assert set(files)=={"ce","boundary_ce"}
 print("FACT_PROBE",save(O/"result.json",{"status":"ACTUAL_FACT_PROBE_PENDING_SOURCE_SEMANTIC_REVIEW","plan_sha256":sha(O/"plan.json"),"journals":files,"rows":list(out.values()),"limits":p["limits"]}),flush=True)
 for r in out.values():print(json.dumps({k:r[k] for k in ("id","scope","direction","fact","source","base_text","base_finish","ce","boundary_ce")},ensure_ascii=False),flush=True)
if __name__=="__main__":{"prepare":prepare,"pack":pack}[sys.argv[1]]()
