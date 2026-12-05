"""Run frozen source-bound consumer on native paired or new numeric-only actual cohorts.
Import exact prior consumer; no changes to anchor/role rules."""
import pathlib as P,json,hashlib,importlib.util,collections as C,argparse
from sacrebleu.metrics import CHRF
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=D/"ngram-bound-fact-consumer.py";assert sha(p)=="21d18ccc2d086e4a005c4282e7253e76a14d00375aef44e962537309cc29681b"
spec=importlib.util.spec_from_file_location("bound",p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
a=argparse.ArgumentParser();a.add_argument("kind",choices=["native","numeric"]);a.add_argument("plan_hash");a.add_argument("result_hash");q=a.parse_args()
folder=D/("ngram-shadow-zhmy-native-v1" if q.kind=="native" else "ngram-fact-numeric-holdout-v1")
c=m.Consumer(folder,q.plan_hash,q.result_hash,"direction")
if q.kind=="native":
 p=R/"r31-k64-small-v1/flores-zhmy200.json";assert sha(p)=="2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63"
 native={r["id"]:r for r in json.loads(p.read_text())["rows"]}
 for r in c.plan["rows"]:
  base=native[r["id"]];assert all(r[k]==base[k] for k in ("source","reference","prompt_ids","direction"))
  r["source_sha256"]=m.text_sha(base["source"])
else:
 assert all(m.text_sha(r["source"])==r["source_sha256"] for r in c.plan["rows"])
rows=[];negative=C.Counter();metric=CHRF(word_order=2);selected=c.plan["rows"];assert len(selected)==(32 if q.kind=="native" else 21)
modes=("observe","selected") if q.kind=="native" else ("observe",)
for i,r in enumerate(selected):
 z=c.rows[r["id"]]
 for mode in modes:
  v=z["modes"][mode]
  if v["finish"]!="stop":
   rows.append(dict(id=r["id"],direction=r["direction"],mode=mode,status="incomplete_abstain",original=v["text"],revised=v["text"],anchor_changes=[],role_changes=[],reference=r["reference"],source=r["source"]));continue
  x=c.consume(r["id"],r["source"],v["raw_tokens"],mode);x.update(reference=r["reference"],source=r["source"]);rows.append(x)
  wrong=selected[(i+1)%len(selected)]
  altered=v["raw_tokens"][:];altered[0]=(altered[0]+1)%120832
  for label,args in (("wrong_source",(r["id"],wrong["source"],v["raw_tokens"],mode)),("wrong_tokens",(r["id"],r["source"],altered,mode)),("wrong_id",("not-a-request",r["source"],v["raw_tokens"],mode))):
   try:c.consume(*args)
   except m.BindingError:negative[label]+=1
   else:raise AssertionError("mismatch accepted "+label)
summary={}
for d in ("zh-my","my-zh"):
 for mode in modes:
  z=[r for r in rows if r["direction"]==d and r["mode"]==mode]
  if not z:continue
  summary[d+"/"+mode]=dict(n=len(z),incomplete=sum(r.get("status")=="incomplete_abstain" for r in z),changed=sum(r["original"]!=r["revised"] for r in z),anchor_edits=sum(len(r["anchor_changes"]) for r in z),role_edits=sum(len(r["role_changes"]) for r in z),baseline=metric.corpus_score([r["original"] for r in z],[[r["reference"] for r in z]]).score,revised=metric.corpus_score([r["revised"] for r in z],[[r["reference"] for r in z]]).score)
out=D/("ngram-bound-fact-consumer-"+q.kind+"-v1");out.mkdir(mode=0o700)
f=out/"result.json"
with f.open("x") as h:json.dump(dict(status="ACTUAL_BOUND_FACT_MEMORY_COHORT",kind=q.kind,plan_sha256=q.plan_hash,result_sha256=q.result_hash,consumer_sha256=sha(p) if q.kind=="numeric" else "21d18ccc2d086e4a005c4282e7253e76a14d00375aef44e962537309cc29681b",negative_rejections=dict(negative),summary=summary,rows=rows,limits="Frozen consumer; native exposed source panel overlaps earlier external design, actual runtime outputs may differ; numeric source-only enriched separate dev groups, not population quality. Reference used only for evaluation. Incomplete outputs untouched; edits require source-level review."),h,ensure_ascii=False,sort_keys=True,indent=2)
print("RESULT",sha(f),json.dumps(summary),"REJECTED",dict(negative),flush=True)
for r in rows:
 if r["original"]!=r["revised"]:print(json.dumps({k:r[k] for k in ("id","direction","mode","source","original","revised","anchor_changes","role_changes")},ensure_ascii=False),flush=True)
