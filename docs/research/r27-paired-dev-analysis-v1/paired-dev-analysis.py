"""Research-only paired loss analysis after the admitted physical model comparison.
Reuse the exact metric and verified journal rows. No model requests, mask selection,
semantic verdict or final acceptance. Keep public dev rows separate from holdouts.
"""
import hashlib,json,math,pathlib,sys,importlib.util
P=pathlib.Path
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
BASE_PLAN="721c6371a7fc7ad823f98188097ea9e941b61d542948167d7963693bf20e20cd"
K64_PLAN="a18f6edb59d5bfac032d8af72eac73ac8f7bcd6861cdadca9c136e75174fb886"
PANEL="116041fcf78fb09792d90a0ccc0f092917a36d330559554297011ccfef5bbca3"
SCORE="6c216472a38ef01526fae45d08fadd93976c31fb84a505fd8d46f1cb301fd954"
HARD=("empty","truncated","digits_differ_from_reference")
def need(x,m):
 if not x:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def load(p,h=None):
 b=p.read_bytes();need(h is None or sha(b)==h,"exact file "+str(p));return json.loads(b)
def summarize(rows,corpus):
 need(len(rows)==72 and len({(x["group"],x["direction"]) for x in rows})==72,"paired matrix")
 out={}
 for n in ("96","64"):
  rec=[]
  for d in DIRS:
   rr=[r for r in rows if r["direction"]==d];need(len(rr)==12,"12 aligned rows")
   loss=[r for r in rr if r["scores"]["128"]-r["scores"][n]>=5]
   new={f:[r["id"] for r in rr if f in r["flags"][n] and f not in r["flags"]["128"]] for f in HARD}
   delta=corpus[d][n]["score"]-corpus[d]["128"]["score"]
   rec.append(dict(direction=d,delta=delta,loss_count=len(loss),new_flag_ids=new,loss_rows=[dict(id=r["id"],group=r["group"],sentence_delta=r["scores"][n]-r["scores"]["128"]) for r in sorted(loss,key=lambda r:(r["scores"][n]-r["scores"]["128"],r["id"]))],recurrent_numeric_loss=delta < -1 and len(loss)>=4))
  # Use primary language directions first, one row per group; retain no more than eight.
  chosen=[];used=set()
  for r in sorted([dict(direction=x["direction"],**y) for x in rec if x["recurrent_numeric_loss"] for y in x["loss_rows"]],key=lambda r:(r["direction"] not in DIRS[:2],r["sentence_delta"],DIRS.index(r["direction"]),r["id"])):
   if r["group"] not in used and len(chosen)<8:chosen.append(r);used.add(r["group"])
  protect=[]
  for d in sorted(DIRS,key=lambda d:(any(r["direction"]==d for r in chosen),DIRS.index(d))):
   valid=[r for r in rows if r["direction"]==d and r["group"] not in used and r["scores"][n]>=r["scores"]["128"] and not set(r["flags"][n])&set(HARD)-set(r["flags"]["128"])]
   if valid:
    r=min(valid,key=lambda r:r["id"]);protect.append(dict(id=r["id"],group=r["group"],direction=d));used.add(r["group"])
   if len(protect)==4:break
  out[n]=dict(directions=rec,priority_mean_delta=sum(x["delta"] for x in rec[:2])/2,worst_delta=min(x["delta"] for x in rec),loss_hypotheses=chosen,protection_hypotheses=protect if len(chosen)>=3 else [],status="NUMERICAL_HYPOTHESES_ONLY" if len(chosen)>=3 and len(protect)==4 else "INSUFFICIENT_RECURRENT_NUMERICAL_EVIDENCE")
 return out
def run(base,k64,snapshot):
 panel=load(snapshot/"panel.json",PANEL);scpath=snapshot/"r21-native-greedy-score.py"
 need(sha(scpath.read_bytes())==SCORE,"exact metric source")
 spec=importlib.util.spec_from_file_location("score",scpath);sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc);e=sc.evaluator()
 # Combined run has already replayed and verified the baseline raw capture.
 bc=load(base/"complete.json");kc=load(k64/"complete.json")
 need(bc["requests"]==156 and bc["status"]=="DIRECT_PHYSICAL_DEV156_COMPLETE_NOT_QUALITY_ACCEPTANCE","baseline terminal")
 need(kc["requests"]==78 and kc["combined_requests"]==234 and kc["status"]=="DIRECT_PHYSICAL_K64_DEV78_COMPLETE_NOT_QUALITY_ACCEPTANCE","K64 terminal")
 br=load(base/"result.json",bc["result_sha256"]);kr=load(k64/"result.json",kc["result_sha256"])
 need(br["plan_sha256"]==BASE_PLAN and kr["plan_sha256"]==K64_PLAN,"reviewed plans")
 rr=panel["rows"];actual={}
 for n in ("128","96","64"):
  root=(k64 if n=="64" else base)/n;b=(root/"runs.jsonl").read_bytes()
  need(sha(b)==kr["journal_sha256"][n] and (n=="64" or sha(b)==br["journal_sha256"][n]),"verified journal")
  j=list(map(json.loads,b.splitlines()));need(len(j)==78,"exact request count")
  by={x["id"]:x for x in j if not x["repeat"]};need(len(by)==72 and set(by)=={r["id"] for r in rr},"exact unique row IDs");actual[n]=by
 rows=[];m=e["chrf_pp"]()
 for r in rr:
  scores={};flags={}
  for n in actual:
   x=actual[n][r["id"]];need(x["direction"]==r["direction"],"paired direction")
   scores[n]=e["score_from_stats"](m,e["segment_stats"](m,[x["text"]],[r["reference"]]))
   flags[n]=e["failure_flags"](r["source"],r["reference"],x["text"],r["direction"].split("-")[1],x["finish"],x["tokens"])
  rows.append(dict(id=r["id"],group=r["group"],direction=r["direction"],scores=scores,flags=flags))
 return dict(status="DEV_NUMERICAL_DIAGNOSIS_ONLY",panel_sha256=PANEL,baseline_result_sha256=bc["result_sha256"],combined_result_sha256=kc["result_sha256"],models=summarize(rows,kr["directions"]),limitations="12 exposed groups, automatic chrF++ and heuristic flags only. No semantic verdict or formal recurrence/quality gate. No mask authorization; any next interventions need fresh admitted physical comparison.")
def selftest():
 rows=[dict(id=f"{d}:{i}",group=str(i),direction=d,scores={"128":80.,"96":70. if d=="zh-my" and i<4 else 80.,"64":65. if d=="my-zh" and i<5 else 80.},flags={"128":[],"96":["digits_differ_from_reference"] if i==0 and d=="zh-my" else [],"64":[]}) for d in DIRS for i in range(12)]
 c={d:{"128":{"score":80.},"96":{"score":76. if d=="zh-my" else 80.},"64":{"score":74. if d=="my-zh" else 80.}} for d in DIRS}
 a=summarize(rows,c);assert len(a["96"]["loss_hypotheses"])==4 and len(a["64"]["loss_hypotheses"])==5 and len(a["96"]["protection_hypotheses"])==4
 assert a["96"]["directions"][0]["new_flag_ids"]["digits_differ_from_reference"]==["zh-my:0"]
 assert a==summarize(rows[::-1],c)
 print("PASS paired six-direction loss/flag analysis, distinct groups and protection hypotheses; no actual scoring or inference")
if __name__=="__main__":
 if sys.argv[1:]==["--selftest"]:selftest()
 elif len(sys.argv)==4:print(json.dumps(run(*map(P,sys.argv[1:])),sort_keys=True,indent=2,allow_nan=False))
 else:raise SystemExit("completed paired research analysis only")
