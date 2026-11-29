"""Exact frozen stage orchestration + synthetic integration. Real CLI disabled.
Hooks must be authenticated, reviewed real implementations before any real use.
"""
import hashlib,json,pathlib,os,fcntl,contextlib,sys,importlib.util,tempfile,signal,time,subprocess
P=pathlib.Path
PIN="4b927480d538d2185082ce7205f08772bb949a1ffca20618cc36e52ff75e7fc9"
def module(name,file):
 s=importlib.util.spec_from_file_location(name,P(__file__).with_name(file));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
t=module("trajectory","trajectory.py");sup=module("supervised","supervised-wave.py");sd=module("owned_stage","owned-stage.py")
def need(v,m):
 if not v:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def atomic(p,x):sup.receipt(p,x)
@contextlib.contextmanager
def locks(paths):
 """Existing lock files only; fail if namespace is aliased/replaced."""
 with contextlib.ExitStack() as stack:
  held=[]
  for p in paths:
   need(p==p.resolve() and p.is_file() and not p.is_symlink(),"lock identity")
   fd=os.open(p,os.O_RDWR|os.O_NOFOLLOW);stack.callback(os.close,fd)
   fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
   s=os.fstat(fd);held.append((p,fd,(s.st_dev,s.st_ino)))
  need(len({i for _,_,i in held})==len(held),"duplicate lock")
  def recheck():
   for p,fd,i in held:
    s=p.stat();f=os.fstat(fd);need(p==p.resolve() and (s.st_dev,s.st_ino)==i==(f.st_dev,f.st_ino),"lock replaced")
  recheck();yield recheck
def verify_receipts(root,run_records,q,*,subset=None):
 """Reject altered/extra/missing output evidence and nonzero process receipts."""
 for r in q["runs"]:
  if subset is not None and r["path"] not in subset:continue
  k=r["run_id"];need(k in run_records,"missing run")
  got=run_records[k];d=root/"traces"/k
  need(t.inventory(d,r)==got["files"],"manifest mismatch")
  proc=root/"process"/k/"process.json";need(t.sha(proc)==got["process_sha256"],"process receipt changed")
  need(json.loads(proc.read_bytes())["status"]=="EXIT_ZERO","process failed")
  if "native_binding_sha256" in got:
   need(t.sha(proc.parent/"native-binding.json")==got["native_binding_sha256"] and t.sha(P(str(d)+".native.tsv"))==got["native_metadata_sha256"],"native receipt changed")
def run(queue_bytes,root,lock_paths,hooks):
 need(sha(queue_bytes)==PIN,"exact queue")
 q=json.loads(queue_bytes);need(len(q["runs"])==48 and len({r["run_id"] for r in q["runs"]})==48,"scope")
 need(root==root.resolve() and not root.exists(),"new run root only")
 # Lock and preflight happen before any staging. External trusted hooks required.
 with locks(lock_paths) as locked:
  root.mkdir(mode=0o700);(root/"traces").mkdir();(root/"process").mkdir();(root/"stages").mkdir()
  records={};stage="identity"
  def check():
   locked();hooks.preflight(stage)
  def bounded(name,fn):
   seconds=hooks.stage_seconds(name) if hasattr(hooks,"stage_seconds") else 30
   return sd.run(fn,root/"stages"/(name+".json"),seconds,check,locked,hooks.export_stage_state,hooks.restore_stage_state)
  try:
   stage="initial";bounded("initial-preflight",lambda:None)
   stage="identity";bounded("identity",hooks.identity)
   for stage in ("build_noop","full128","noop128","noop_gate","build_masked","masked128","compact96","masked_gate"):
    if stage=="build_noop":bounded(stage,lambda:hooks.build_noop(root));continue
    if stage=="build_masked":
     bounded(stage,lambda:(verify_receipts(root,records,q,subset={"full128","noop128"}),hooks.build_masked(root)));continue
    if stage=="noop_gate":
     bounded(stage,lambda:(verify_receipts(root,records,q,subset={"full128","noop128"}),hooks.noop_gate(root,q)));continue
    if stage=="masked_gate":
     bounded(stage,lambda:(verify_receipts(root,records,q),hooks.masked_gate(root,q)));continue
    for r in [v for v in q["runs"] if v["path"]==stage]:
     k=r["run_id"];need(k not in records,"attempt repeated")
     dest=root/"traces"/k;dest.parent.mkdir(parents=True,exist_ok=True)
     pd=root/"process"/k;pd.parent.mkdir(parents=True,exist_ok=True)
     argv,env,deadline=bounded("command-"+k.replace("/","-"),lambda:hooks.command(r,dest))
     result=sup.run(argv,pd,env,deadline,preflight=locked,cwd=getattr(hooks,"cwd",None),monitor=(lambda:(locked(),hooks.monitor(r,dest))) if hasattr(hooks,"monitor") else locked)
     need(result["status"]=="EXIT_ZERO","trajectory failure "+k)
     def validate_and_inventory():
      record=dict(run_id=k,files=t.inventory(dest,r),process_sha256=t.sha(pd/"process.json"))
      hooks.validate_run(r,dest)
      if hasattr(hooks,"provenance_receipt"):record.update(hooks.provenance_receipt(r))
      atomic(pd/"accepted-output.json",record)
      return record
     record=bounded("validate-"+k.replace("/","-"),validate_and_inventory)
     records[k]=record
     # Require observer control at end of each pair, before another row.
     if r["observer"]:bounded("observer-"+k.replace("/","-"),lambda:hooks.observer_pair(root,r))
   bounded("final-receipts",lambda:verify_receipts(root,records,q))
   result=dict(status="ORCHESTRATION_COMPLETE_NOT_INDEPENDENT_ACCEPTANCE",runs=48,queue_sha256=PIN,records=records)
   if hasattr(hooks,"provenance_receipt"):
    result["gate_sha256"]=bounded("gate-hashes",lambda:{n:t.sha(root/n) for n in ("noop-gate.json","masked-gate.json","compact-byte-oracle.json")})
   bounded("terminal-publish",lambda:atomic(root/"complete.json",result))
   return result
  except BaseException as e:
   atomic(root/"failed.json",dict(status="STOPPED_PRESERVED",stage=stage,error=type(e).__name__+": "+str(e),completed_runs=len(records),records=records))
   raise
def synthetic_worker(run_path,dest):
 r=json.loads(P(run_path).read_bytes());d=P(dest);d.mkdir()
 for s in r["steps"]:
  # Deliberately minimal synthetic binary: same step header and logits as production,
  # no 47-layer tensor data. Tests stage ordering and inventory, not model arithmetic.
  import struct
  n=s["tokens"];b=struct.pack("<Iiiii",0x52323731,s["position"],n,2,0)+struct.pack("<"+"f"*(n*2),*([1.,2.]*n))
  (d/f"step-{s['step']}.bin").write_bytes(b)
class Fake:
 def __init__(self,p,fault=None):self.p=p;self.fault=fault;self.events=[];self.spawn=0
 def export_stage_state(self):return dict(events=self.events,spawn=self.spawn)
 def restore_stage_state(self,state):self.events=state["events"];self.spawn=state["spawn"]
 def preflight(self,stage):pass
 def identity(self):self.events.append("identity")
 def build_noop(self,root):
  self.events.append("noop")
  if self.fault=="build":raise ValueError("intentional build failure")
 def build_masked(self,root):self.events.append("masked")
 def command(self,r,dest):
  self.spawn+=1;fn=self.p/f"input-{self.spawn}.json";fn.write_bytes(canon(r))
  if self.fault=="exit" and self.spawn==2:return [sys.executable,"-c","raise SystemExit(7)"],{"PATH":"/usr/bin:/bin","LANG":"C"},3
  return [sys.executable,str(P(__file__).resolve()),"--worker",str(fn),str(dest)],{"PATH":"/usr/bin:/bin","LANG":"C"},3
 def validate_run(self,r,dest):
  for s in r["steps"]:t.read(dest/f"step-{s['step']}.bin",s,False,r["width"],{},r["path"])
 def observer_pair(self,root,r):
  k=r["run_id"];on=root/"traces"/k;off=root/"traces"/k.rsplit("/",1)[0]/"off"
  for s in r["steps"]:
   n=f"step-{s['step']}.bin";need((on/n).read_bytes()==(off/n).read_bytes(),"fake observer mismatch")
 def noop_gate(self,root,q):
  self.events.append("noop_gate")
  if self.fault=="noop":raise ValueError("intentional no-op failure")
  for r in q["runs"]:
   if r["path"]=="noop128":
    k=r["run_id"];need(t.inventory(root/"traces"/k,r)==t.inventory(root/"traces"/k.replace("noop128/","full128/"),r),"fake no-op")
 def masked_gate(self,root,q):
  self.events.append("masked_gate")
  if self.fault=="compare":raise ValueError("intentional compare failure")
  for r in q["runs"]:
   if r["path"]=="compact96":
    k=r["run_id"];need(t.inventory(root/"traces"/k,r)==t.inventory(root/"traces"/k.replace("compact96/","masked128/"),r),"fake mask")
def selftest(q):
 with tempfile.TemporaryDirectory() as d:
  p=P(d).resolve();ls=[p/"pipeline.lock",p/"batch.lock"]
  for f in ls:f.touch()
  h=Fake(p);r=run(q,p/"good",ls,h);assert r["runs"]==48 and h.spawn==48 and h.events==["identity","noop","noop_gate","masked","masked_gate"]
  assert sum(len(v["files"]) for v in r["records"].values())==512
  for fault,n in (("exit",2),("noop",24),("build",0),("compare",48)):
   h=Fake(p,fault)
   try:run(q,p/fault,ls,h)
   except ValueError:pass
   else:raise AssertionError("failure accepted")
   assert h.spawn==n and (fault=="compare" or "masked" not in h.events) and (p/fault/"failed.json").exists() and not (p/fault/"complete.json").exists()
  with locks(ls):
   try:run(q,p/"busy",ls,Fake(p))
   except BlockingIOError:pass
   else:raise AssertionError("lock bypass")
  assert not (p/"busy").exists()
  h=Fake(p)
  try:run(q,p/"good",ls,h)
  except ValueError:pass
  else:raise AssertionError("resume/reuse accepted")
  print("PASS 48 fake trajectories/512 files; stage ordering, no-op failure, nonzero exit, lock contention, rerun rejection. No real model execution.")
if __name__=="__main__":
 if len(sys.argv)==4 and sys.argv[1]=="--worker":synthetic_worker(*sys.argv[2:])
 elif sys.argv[1:]==["--selftest"]:selftest(P(__file__).with_name("successor-queue.json").read_bytes())
 else:raise SystemExit("REAL CLI DISABLED")
