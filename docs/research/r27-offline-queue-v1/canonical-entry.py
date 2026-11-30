"""Single reviewed-entry contract, synthetic adapter test. Real CLI stays disabled.
External authority anchor is supplied by independent handoff, never minted here."""
import pathlib,hashlib,json,sqlite3,sys,datetime,tempfile,importlib.util,os,time,re,math
P=pathlib.Path
def need(v,m):
 if not v:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def dig(x):return hashlib.sha256(canon(x)).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCOPE="R27_CPU48_PINNED_LABEL_SUCCESSOR_SINGLE_ATTEMPT"
PREDECESSOR_SCOPE="R27_M0_CPU48_SINGLE_ATTEMPT"
PREDECESSOR_TASK_SHA256="f8425d181c22920a99dc237d92054714adb2d4b49069ca519e801ec41e073501"
LABEL_POLICY="R27_PINNED_CONVERTER_LABELS_V1"
SOURCE_HEADER_SHA256="aa7df89983ceb9a0278905e683f0568ba426d62a824155a538e0359eba6f049f"
COMPACT_HEADER_SHA256="9a9277813bad6adc1a8d11e2dc00ebcb62ddf130609d5e45ba5b0f661c31e3c0"
FINETUNE_RAW_SHA256="cf02126f771cf710c7ba02254a1a53753dc5fb5b42a39abb17547c7acf13acfc"

def check(anchor,task,review,refs,code_root,now):
 need(anchor["scope"]==SCOPE and task["scope"]==review["scope"]==SCOPE,"scope")
 need(task.get("predecessor_task_sha256")==PREDECESSOR_TASK_SHA256 and task.get("metadata_policy")==LABEL_POLICY,"exact successor predecessor/policy")
 need(task.get("source_header_sha256")==SOURCE_HEADER_SHA256 and task.get("compact_header_sha256")==COMPACT_HEADER_SHA256,"exact actual header pins")
 need(dig(task)==anchor["task_sha256"] and dig(review)==anchor["review_sha256"] and refs==anchor["refs"],"external immutable receipts")
 need(task["head"]==review["head"]==anchor["head"] and task["tree"]==review["tree"]==anchor["tree"],"exact source")
 need(review["task_sha256"]==dig(task) and review["independent"] is True and review["verdict"]=="ACCEPT_SCOPED_REAL_MECHANISM_ONLY","review")
 need(task["owner_availability_confirmed"] is True and task["expires_epoch"]>=now>=task["issued_epoch"] and review["revoked"] is False,"availability/freshness")
 need(task["code_manifest"]==review["code_manifest"] and set(task["code_manifest"])==set(anchor["required_code"]) and task["code_manifest"],"exact code inventory")
 for n,h in task["code_manifest"].items():
  p=code_root/n;need(p.resolve().is_relative_to(code_root) and p.is_file() and not p.is_symlink() and sha(p)==h,"code pin "+n)
 need(task["root"]==anchor["root"] and task["run_root"]==anchor["run_root"] and task["locks"]==anchor["locks"],"canonical paths")
 need(task["registry"]==anchor["registry"] and task["runner_sha256"]==review["runner_sha256"] and task["queue_sha256"]==review["queue_sha256"],"runner/queue/registry")
 return dig(task)
def stage_value(root,name):
 p=root/"stages"/(name+".json");q=root/"stages"/(name+".worker.json")
 need(json.loads(p.read_bytes())["status"]=="COMPLETED","stage receipt")
 x=json.loads(q.read_bytes());need(x["status"]=="WORKER_COMPLETE","worker receipt")
 return x["value"]
def gate_evidence(q,records,noop,masked,byte,tensor_names):
 expected=lambda paths:{r["run_id"]:records[r["run_id"]]["files"] for r in q["runs"] if r["path"] in paths}
 need(noop["manifest"]==expected({"full128","noop128"}) and masked["manifest"]==expected({"full128","masked128","compact96"}),"gate exact manifest")
 need(noop["status"]=="EXACT_FORWARD_NOOP_COMPARISON_NOT_INDEPENDENT_ACCEPTANCE" and noop["positions"]==885 and noop["steps"]==64 and noop["route_rows"]==41595,"no-op coverage")
 need(masked["status"]=="DIAGNOSTIC_COMPARISON_NOT_INDEPENDENT_ACCEPTANCE" and masked["route_rows"]==41595 and masked["pass_proposed_threshold"] is True and type(masked["changed"]) is int and masked["changed"]>0,"physical gate")
 wanted=[(r["row"]["direction"],st) for r in q["runs"] if r["path"]=="full128" and r["observer"] for st in r["steps"]]
 steps=masked["steps"];need(len(steps)==len(wanted)==64,"physical step coverage")
 # Compare by exact direction and step rather than trusting list order.
 expected_steps={(d,s["step"]):s for d,s in wanted};seen=set();total=changed=0
 for x in steps:
  k=(x["direction"],x["step"]["step"]);need(k in expected_steps and k not in seen and x["step"]==expected_steps[k],"physical step identity");seen.add(k)
  r=x["route"];m=x["logits"];need(type(r["rows"]) is int and r["rows"]==47*x["step"]["tokens"] and type(r["changed"]) is int and 0<=r["changed"]<=r["rows"],"route counts")
  need(r["set_mismatches"]==r["order_mismatches"]==m["argmax_mismatches"]==0 and all(math.isfinite(v) and 0<=v<=limit for v,limit in ((r["weight_max_abs"],1e-6),(m["max_abs"],1e-3),(m["max_nmse"],1e-6))) and x["threshold_pass"] is True,"physical thresholds")
  total+=r["rows"];changed+=r["changed"]
 need(total==masked["route_rows"] and changed==masked["changed"],"physical aggregate")
 need(byte["source_header_sha256"]==SOURCE_HEADER_SHA256 and byte["compact_header_sha256"]==COMPACT_HEADER_SHA256 and byte["metadata_label_differences"]=={
  "general.name":{"source":"08ae9acea91abe265c6236e757e49d8851e1ce06","compact":"K96"},
  "general.size_label":{"source":"128x1.9B","compact":"96x1.9B"},
  "general.finetune":{"source_type":8,"source_raw_sha256":FINETUNE_RAW_SHA256,"compact":"ABSENT"}},"exact converter metadata receipt")
 ts=byte["tensor_sha256"]
 need(byte["status"]=="ALL_TENSOR_BYTES_VERIFIED_NOT_FORWARD_EQUIVALENCE" and byte["metadata_equal_except_expert_count"] is False and byte["metadata_policy"]==LABEL_POLICY and byte["tensor_descriptors_verified"]==766 and byte["tensors_verified"]==len(tensor_names)==766 and set(ts)==tensor_names and all(isinstance(x,str) and re.fullmatch(r"[0-9a-f]{64}",x) for x in ts.values()),"exact tensor inventory")
def validate_terminal(root,out,queue_sha,queue_bytes,*,require_native=False,native_hooks=None):
 need(isinstance(out,dict) and out.get("status")=="ORCHESTRATION_COMPLETE_NOT_INDEPENDENT_ACCEPTANCE" and out.get("queue_sha256")==queue_sha and out.get("runs")==48,"terminal result")
 need(isinstance(out.get("records"),dict) and len(out["records"])==48 and sum(len(x["files"]) for x in out["records"].values())==512,"terminal inventory")
 need((root/"complete.json").is_file() and json.loads((root/"complete.json").read_bytes())==out and not (root/"failed.json").exists(),"durable terminal receipt")
 need(hashlib.sha256(queue_bytes).hexdigest()==queue_sha,"terminal queue identity")
 q=json.loads(queue_bytes);need(set(out["records"])=={r["run_id"] for r in q["runs"]},"exact terminal runs")
 sp=importlib.util.spec_from_file_location("wave",P(__file__).with_name("wave-orchestrator.py"));w=importlib.util.module_from_spec(sp);sp.loader.exec_module(w)
 w.verify_receipts(root,out["records"],q)
 if require_native:
  need(set(out.get("gate_sha256",{}))=={"noop-gate.json","masked-gate.json","compact-byte-oracle.json"},"real gate inventory")
  for n,h in out["gate_sha256"].items():need(sha(root/n)==h,"gate receipt identity")
  noop=json.loads((root/"noop-gate.json").read_bytes());masked=json.loads((root/"masked-gate.json").read_bytes());byte=json.loads((root/"compact-byte-oracle.json").read_bytes())
  need(native_hooks is not None and native_hooks.root==root,"reviewed native contract required")
  names=native_hooks.terminal_artifacts()
  gate_evidence(q,out["records"],noop,masked,byte,names)
  for stage,n in (("noop_gate","noop-gate.json"),("masked_gate","masked-gate.json")):
   need(stage_value(root,stage)==[None,out["gate_sha256"][n]],"gate worker value")
  for run in q["runs"]:
   k=run["run_id"];got=out["records"][k];dest=root/"traces"/k;pd=root/"process"/k
   need(set(got)=={"run_id","files","process_sha256","native_binding_sha256","native_metadata_sha256"} and got["run_id"]==k,"native record fields")
   need(json.loads((pd/"accepted-output.json").read_bytes())==got and stage_value(root,"validate-"+k.replace("/","-"))==got,"accepted producer record")
   native_hooks.verify_binding(run,dest,publish=False)
  need(stage_value(root,"gate-hashes")==out["gate_sha256"],"terminal gate hashes")

 for k in out["records"]:
  p=root/"process"/k/"process.json";pr=json.loads(p.read_bytes())
  need(type(pr.get("exit_code")) is int and pr["exit_code"]==0,"terminal process exit")
 return out
def dispatch(anchor,task,review,refs,code_root,adapter,clock,queue_bytes):
 """Adapter is fixed by reviewed entrypoint. Synthetic test exercises same reservation.
 Actual GitHub fetch+live hook bootstrap remains gated on independent deployment."""
 ident=check(anchor,task,review,refs,code_root,clock());p=P(anchor["registry"])
 # The fixed adapter performs bounded, read-only header preflight BEFORE any reservation.
 adapter.pre_reservation()
 check(anchor,task,review,refs,code_root,clock())
 need(p==p.resolve() and p.is_file() and not p.is_symlink(),"existing predecessor registry required")
 db=sqlite3.connect(p,isolation_level=None,timeout=5);db.execute("PRAGMA synchronous=FULL")
 try:
  db.execute("CREATE TABLE IF NOT EXISTS runs(scope TEXT PRIMARY KEY, task TEXT, state TEXT)")
  db.execute("BEGIN IMMEDIATE")
  try:
   need(db.execute("SELECT task,state FROM runs WHERE scope=?",(PREDECESSOR_SCOPE,)).fetchone()==(PREDECESSOR_TASK_SHA256,"FAILED"),"exact prior failed attempt required")
   db.execute("INSERT INTO runs VALUES(?,?,?)",(SCOPE,ident,"RESERVED"));db.execute("COMMIT")
  except BaseException:db.execute("ROLLBACK");raise
  try:
   # Re-fetch/compare authenticated external references, then recheck code before dispatch.
   need(adapter.current_refs()==refs,"receipt changed/revoked");check(anchor,task,review,refs,code_root,clock())
   out=adapter.execute(P(anchor["run_root"]),[P(x) for x in anchor["locks"]])
   # Fixed real adapter re-acquires canonical locks, verifies final evidence
   # in a bounded worker, and retains locks through the registry terminal update.
   if hasattr(adapter,"terminal_guard"):
    with adapter.terminal_guard(out):
     need(db.execute("UPDATE runs SET state='COMPLETE' WHERE scope=? AND state='RESERVED'",(SCOPE,)).rowcount==1,"registry terminal transition")
   else:
    validate_terminal(P(anchor["run_root"]),out,task["queue_sha256"],queue_bytes)
    need(db.execute("UPDATE runs SET state='COMPLETE' WHERE scope=? AND state='RESERVED'",(SCOPE,)).rowcount==1,"registry terminal transition")
   return out
  except BaseException:db.execute("UPDATE runs SET state='FAILED' WHERE scope=? AND state='RESERVED'",(SCOPE,));raise
 finally:db.close()
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=P(d).resolve();(p/"code").write_text("fixture")
  qb=P(__file__).with_name("successor-queue.json").read_bytes();qh=hashlib.sha256(qb).hexdigest()
  t=dict(scope=SCOPE,predecessor_task_sha256=PREDECESSOR_TASK_SHA256,metadata_policy=LABEL_POLICY,source_header_sha256=SOURCE_HEADER_SHA256,compact_header_sha256=COMPACT_HEADER_SHA256,head="1"*40,tree="2"*40,owner_availability_confirmed=True,issued_epoch=10,expires_epoch=20,code_manifest={"code":sha(p/"code")},root=str(p),run_root=str(p/"run"),locks=[str(p/"a"),str(p/"b")],registry=str(p/"registry.sqlite"),runner_sha256="a"*64,queue_sha256=qh)
  r=dict(scope=SCOPE,head=t["head"],tree=t["tree"],task_sha256=dig(t),independent=True,verdict="ACCEPT_SCOPED_REAL_MECHANISM_ONLY",revoked=False,code_manifest=t["code_manifest"],runner_sha256=t["runner_sha256"],queue_sha256=t["queue_sha256"])
  refs={"task":dict(id=1,body_sha256="c"*64,updated_at="frozen"),"review":dict(id=2,body_sha256="d"*64,updated_at="frozen")}
  a={k:t[k] for k in ("scope","head","tree","root","run_root","locks","registry")};a.update(task_sha256=dig(t),review_sha256=dig(r),refs=refs,required_code=["code"])
  class Fake:
   def pre_reservation(self):pass
   def current_refs(self):return refs
   def execute(self,root,locks):
    assert root==p/"run" and locks==[p/"a",p/"b"]
    # Use the same fully exercised fake orchestration, not invented counts.
    sp=importlib.util.spec_from_file_location("wave",P(__file__).with_name("wave-orchestrator.py"));w=importlib.util.module_from_spec(sp);sp.loader.exec_module(w)
    for f in locks:f.touch()
    return w.run(qb,root,locks,w.Fake(p))
  for tt,rr,ff,tm in ((dict(t,locks=[str(p/"other")]),r,refs,15),(t,r,dict(refs,review={}),15),(t,r,refs,21),(t,dict(r,revoked=True),refs,15)):
   try:dispatch(a,tt,rr,ff,p,Fake(),lambda:tm,qb)
   except ValueError:pass
   else:raise AssertionError("wrong admission")
  # Separate synthetic attempt namespace for a failed return.
  pp=p/"failure.sqlite";tt=dict(t,registry=str(pp));rr=dict(r,task_sha256=dig(tt));aa=dict(a,registry=str(pp),task_sha256=dig(tt),review_sha256=dig(rr))
  def seed_old(path,state="FAILED",digest=PREDECESSOR_TASK_SHA256):
   with sqlite3.connect(path) as db:
    db.execute("CREATE TABLE IF NOT EXISTS runs(scope TEXT PRIMARY KEY, task TEXT, state TEXT)")
    db.execute("INSERT INTO runs VALUES(?,?,?)",(PREDECESSOR_SCOPE,digest,state))
  class HeaderFailure(Fake):
   def pre_reservation(self):raise ValueError("header failure")
  try:dispatch(a,t,r,refs,p,HeaderFailure(),lambda:15,qb)
  except ValueError:pass
  else:raise AssertionError("header failure accepted")
  assert not P(a["registry"]).exists()
  # Missing or nonfailed predecessor cannot reserve the new scope.
  for state,digest in (("RESERVED",PREDECESSOR_TASK_SHA256),("FAILED","0"*64)):
   alt=p/("bad-"+state+".sqlite");seed_old(alt,state,digest)
   at=dict(t,registry=str(alt));ar=dict(r,task_sha256=dig(at));aa2=dict(a,registry=str(alt),task_sha256=dig(at),review_sha256=dig(ar))
   try:dispatch(aa2,at,ar,refs,p,Fake(),lambda:15,qb)
   except ValueError:pass
   else:raise AssertionError("invalid predecessor accepted")
   with sqlite3.connect(alt) as db:assert db.execute("SELECT scope,task,state FROM runs").fetchall()==[(PREDECESSOR_SCOPE,digest,state)]
  alt=p/"missing-row.sqlite"
  with sqlite3.connect(alt) as db:db.execute("CREATE TABLE runs(scope TEXT PRIMARY KEY,task TEXT,state TEXT)")
  at=dict(t,registry=str(alt));ar=dict(r,task_sha256=dig(at));aa2=dict(a,registry=str(alt),task_sha256=dig(at),review_sha256=dig(ar))
  try:dispatch(aa2,at,ar,refs,p,Fake(),lambda:15,qb)
  except ValueError:pass
  else:raise AssertionError("missing predecessor accepted")
  with sqlite3.connect(alt) as db:assert not db.execute("SELECT * FROM runs").fetchall()
  seed_old(pp);seed_old(P(a["registry"]))
  class Failed(Fake):
   def execute(self,root,locks):return {"status":"FAILED"}
  try:dispatch(aa,tt,rr,refs,p,Failed(),lambda:15,qb)
  except ValueError:pass
  else:raise AssertionError("failed return accepted")
  with sqlite3.connect(pp) as db:assert db.execute("SELECT state FROM runs WHERE scope=?",(SCOPE,)).fetchone()[0]=="FAILED" and db.execute("SELECT task,state FROM runs WHERE scope=?",(PREDECESSOR_SCOPE,)).fetchone()==(PREDECESSOR_TASK_SHA256,"FAILED")
  complete=dispatch(a,t,r,refs,p,Fake(),lambda:15,qb);assert complete["runs"]==48
  try:validate_terminal(p/"run",complete,qh,qb,require_native=True)
  except ValueError:pass
  else:raise AssertionError("fake output accepted as native")
  try:dispatch(a,t,r,refs,p,Fake(),lambda:15,qb)
  except sqlite3.IntegrityError:pass
  else:raise AssertionError("replay")
  with sqlite3.connect(P(a["registry"])) as db:assert db.execute("SELECT task,state FROM runs WHERE scope=?",(PREDECESSOR_SCOPE,)).fetchone()==(PREDECESSOR_TASK_SHA256,"FAILED")
 print("PASS successor predecessor binding, pre-reservation negative, preserved FAILED row, one-shot reservation and replay rejection; synthetic only")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
