"""Single reviewed-entry contract, synthetic adapter test. Real CLI stays disabled.
External authority anchor is supplied by independent handoff, never minted here."""
import pathlib,hashlib,json,sqlite3,sys,datetime,tempfile,importlib.util,os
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
 need(task["code_manifest"]==review["code_manifest"] and task["code_manifest"],"code manifest")
 for n,h in task["code_manifest"].items():
  p=code_root/n;need(p.resolve().is_relative_to(code_root) and p.is_file() and not p.is_symlink() and sha(p)==h,"code pin "+n)
 need(task["root"]==anchor["root"] and task["run_root"]==anchor["run_root"] and task["locks"]==anchor["locks"],"canonical paths")
 need(task["registry"]==anchor["registry"] and task["runner_sha256"]==review["runner_sha256"] and task["queue_sha256"]==review["queue_sha256"],"runner/queue/registry")
 return dig(task)
def dispatch(anchor,task,review,refs,code_root,adapter,now):
 """Adapter is fixed by reviewed entrypoint. Synthetic test exercises same reservation.
 Actual GitHub fetch+live hook bootstrap remains gated on independent deployment."""
 ident=check(anchor,task,review,refs,code_root,now);p=P(anchor["registry"])
 need(p==p.resolve() and p.parent.is_dir(),"registry path")
 db=sqlite3.connect(p,isolation_level=None,timeout=5);db.execute("PRAGMA synchronous=FULL")
 try:
  db.execute("CREATE TABLE IF NOT EXISTS runs(scope TEXT PRIMARY KEY, task TEXT, state TEXT)")
  db.execute("BEGIN IMMEDIATE")
  try:db.execute("INSERT INTO runs VALUES(?,?,?)",(SCOPE,ident,"RESERVED"));db.execute("COMMIT")
  except BaseException:db.execute("ROLLBACK");raise
  try:
   # Re-fetch/compare authenticated external references, then recheck code before dispatch.
   need(adapter.current_refs()==refs,"receipt changed/revoked");check(anchor,task,review,refs,code_root,now)
   out=adapter.execute(P(anchor["run_root"]),[P(x) for x in anchor["locks"]])
   db.execute("UPDATE runs SET state='COMPLETE' WHERE scope=? AND state='RESERVED'",(SCOPE,));return out
  except BaseException:db.execute("UPDATE runs SET state='FAILED' WHERE scope=? AND state='RESERVED'",(SCOPE,));raise
 finally:db.close()
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=P(d).resolve();(p/"code").write_text("fixture")
  t=dict(scope=SCOPE,head="1"*40,tree="2"*40,owner_availability_confirmed=True,issued_epoch=10,expires_epoch=20,code_manifest={"code":sha(p/"code")},root=str(p),run_root=str(p/"run"),locks=[str(p/"a"),str(p/"b")],registry=str(p/"registry.sqlite"),runner_sha256="a"*64,queue_sha256="b"*64)
  r=dict(scope=SCOPE,head=t["head"],tree=t["tree"],task_sha256=dig(t),independent=True,verdict="ACCEPT_SCOPED_REAL_MECHANISM_ONLY",revoked=False,code_manifest=t["code_manifest"],runner_sha256=t["runner_sha256"],queue_sha256=t["queue_sha256"])
  refs={"task":dict(id=1,body_sha256="c"*64,updated_at="frozen"),"review":dict(id=2,body_sha256="d"*64,updated_at="frozen")}
  a={k:t[k] for k in ("scope","head","tree","root","run_root","locks","registry")};a.update(task_sha256=dig(t),review_sha256=dig(r),refs=refs)
  class Fake:
   def current_refs(self):return refs
   def execute(self,root,locks):assert root==p/"run" and locks==[p/"a",p/"b"];return "synthetic"
  for tt,rr,ff,tm in ((dict(t,locks=[str(p/"other")]),r,refs,15),(t,r,dict(refs,review={}),15),(t,r,refs,21),(t,dict(r,revoked=True),refs,15)):
   try:dispatch(a,tt,rr,ff,p,Fake(),tm)
   except ValueError:pass
   else:raise AssertionError("wrong admission")
  assert dispatch(a,t,r,refs,p,Fake(),15)=="synthetic"
  try:dispatch(a,t,r,refs,p,Fake(),15)
  except sqlite3.IntegrityError:pass
  else:raise AssertionError("replay")
 print("PASS exact task/code/receipt/path/expiry binding and durable attempt reservation; synthetic adapter, real authority/dispatch NOT_RUN")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
