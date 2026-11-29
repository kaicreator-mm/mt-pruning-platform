"""Single reviewed-entry contract, synthetic adapter test. Real CLI stays disabled.
External authority anchor is supplied by independent handoff, never minted here."""
import pathlib,hashlib,json,sqlite3,sys,datetime,tempfile,importlib.util,os,time
P=pathlib.Path
def need(v,m):
 if not v:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def dig(x):return hashlib.sha256(canon(x)).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCOPE="R27_M0_CPU48_SINGLE_ATTEMPT"
def check(anchor,task,review,refs,code_root,now):
 need(anchor["scope"]==SCOPE and task["scope"]==review["scope"]==SCOPE,"scope")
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
def validate_terminal(root,out,queue_sha,queue_bytes,*,require_native=False):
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
  need(noop["status"]=="EXACT_FORWARD_NOOP_COMPARISON_NOT_INDEPENDENT_ACCEPTANCE" and noop["positions"]==885 and noop["route_rows"]==41595,"real no-op")
  need(masked["pass_proposed_threshold"] is True and masked["route_rows"]==41595 and masked["changed"]>0,"real equivalence")
  need(byte["tensors_verified"]==766,"real byte oracle")
  need(all("native_binding_sha256" in r and "native_metadata_sha256" in r for r in out["records"].values()),"all native provenance")
 for k in out["records"]:
  p=root/"process"/k/"process.json";pr=json.loads(p.read_bytes())
  need(type(pr.get("exit_code")) is int and pr["exit_code"]==0,"terminal process exit")
 return out
def dispatch(anchor,task,review,refs,code_root,adapter,clock,queue_bytes):
 """Adapter is fixed by reviewed entrypoint. Synthetic test exercises same reservation.
 Actual GitHub fetch+live hook bootstrap remains gated on independent deployment."""
 ident=check(anchor,task,review,refs,code_root,clock());p=P(anchor["registry"])
 need(p==p.resolve() and p.parent.is_dir(),"registry path")
 db=sqlite3.connect(p,isolation_level=None,timeout=5);db.execute("PRAGMA synchronous=FULL")
 try:
  db.execute("CREATE TABLE IF NOT EXISTS runs(scope TEXT PRIMARY KEY, task TEXT, state TEXT)")
  db.execute("BEGIN IMMEDIATE")
  try:db.execute("INSERT INTO runs VALUES(?,?,?)",(SCOPE,ident,"RESERVED"));db.execute("COMMIT")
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
  t=dict(scope=SCOPE,head="1"*40,tree="2"*40,owner_availability_confirmed=True,issued_epoch=10,expires_epoch=20,code_manifest={"code":sha(p/"code")},root=str(p),run_root=str(p/"run"),locks=[str(p/"a"),str(p/"b")],registry=str(p/"registry.sqlite"),runner_sha256="a"*64,queue_sha256=qh)
  r=dict(scope=SCOPE,head=t["head"],tree=t["tree"],task_sha256=dig(t),independent=True,verdict="ACCEPT_SCOPED_REAL_MECHANISM_ONLY",revoked=False,code_manifest=t["code_manifest"],runner_sha256=t["runner_sha256"],queue_sha256=t["queue_sha256"])
  refs={"task":dict(id=1,body_sha256="c"*64,updated_at="frozen"),"review":dict(id=2,body_sha256="d"*64,updated_at="frozen")}
  a={k:t[k] for k in ("scope","head","tree","root","run_root","locks","registry")};a.update(task_sha256=dig(t),review_sha256=dig(r),refs=refs,required_code=["code"])
  class Fake:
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
  class Failed(Fake):
   def execute(self,root,locks):return {"status":"FAILED"}
  try:dispatch(aa,tt,rr,refs,p,Failed(),lambda:15,qb)
  except ValueError:pass
  else:raise AssertionError("failed return accepted")
  with sqlite3.connect(pp) as db:assert db.execute("SELECT state FROM runs").fetchone()[0]=="FAILED"
  complete=dispatch(a,t,r,refs,p,Fake(),lambda:15,qb);assert complete["runs"]==48
  try:validate_terminal(p/"run",complete,qh,qb,require_native=True)
  except ValueError:pass
  else:raise AssertionError("fake output accepted as native")
  try:dispatch(a,t,r,refs,p,Fake(),lambda:15,qb)
  except sqlite3.IntegrityError:pass
  else:raise AssertionError("replay")
 print("PASS exact task/code/receipt/path/expiry binding and durable attempt reservation; synthetic adapter, real authority/dispatch NOT_RUN")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
