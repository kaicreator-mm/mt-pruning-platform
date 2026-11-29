"""Preparation-only integration of future admitted real CPU mechanism hooks.
NO executable entrypoint, no actual approval or live V100 access in this batch.
Independent trust anchors, real binary/ABI/runtime inventory and actual resource
checks MUST be supplied by a separate reviewed task; do not fabricate receipts.
"""
import pathlib,sys,json,importlib.util,subprocess,os,shutil,time,re
P=pathlib.Path
def module(n,f):
 s=importlib.util.spec_from_file_location(n,P(__file__).with_name(f));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
a=module("admission","admission-contract.py");g=module("gates","runtime-gates.py");b=module("builder","masked-builder.py");t=module("trajectory","trajectory.py");i=module("input","input-binding.py");o=module("observed","observed-validation.py");n=module("noop","noop-comparator.py");w=module("wave","wave-orchestrator.py");v=module("bytes","compact-byte-verification.py")
def need(v,m):
 if not v:raise ValueError(m)
ROOT=P("/home/cc/.cache/mt-pruning")
SLICER=P("/home/cc/mt-pruning-r25-pilot/docs/research/r20-p13-direct-gguf-slice.py")
SLICER_SHA="7ad4ad5049c0112f96f8984b57547254c4974dab29e1739fe27d5530b2ec176f"
BIAS_SHA="61e532de6d5d223bac86a6066548b865afea2a1afc1ff58a04808dc46ec1aa5f"
SOURCE_SIZE=60159655456
class RealHooks:
 def __init__(self,trust,task,review,queue_bytes,inputs,mask,inventory_bytes,bias_bytes,predecessor_bytes):
  a.validate(trust,task,review,queue_bytes,inputs)
  need(a.sha(a.canon(mask))==a.MASK and a.sha(bias_bytes)==BIAS_SHA and a.sha(predecessor_bytes)=="448e942ff453cc571ae8b1480bc0c6c49e3c86e351255bf8cbd737bb0b96dcdd","frozen artifacts")
  need(a.sha(inventory_bytes)==task["runtime_inventory_sha256"],"inventory")
  need(re.fullmatch(r"[A-Za-z0-9_-]{1,80}",task["run_id"]),"run ID")
  self.root=ROOT/"r27-mechanism-runs-v1"/task["run_id"]
  need(str(self.root)==task["run_root"] and self.root==self.root.resolve(),"run root")
  self.cwd=self.root/"empty-cwd";self.env=task["environment"];self.task=task;self.q=json.loads(queue_bytes);self.inputs=inputs;self.mask=mask
  self.inv=json.loads(inventory_bytes);self.bias=json.loads(bias_bytes);self.predecessor=json.loads(predecessor_bytes)
  self.runner=P(task["runner_path"]);need(self.runner.is_absolute() and self.runner==self.runner.resolve() and self.runner.is_relative_to(ROOT) and self.inv["files"].get(str(self.runner))==task["runner_sha256"],"runner pin")
  need(type(task["trajectory_timeout_seconds"]) is int and 1<=task["trajectory_timeout_seconds"]<=14400 and type(task["overall_timeout_seconds"]) is int and 1<=task["overall_timeout_seconds"]<=259200,"reviewed deadlines")
  self.start=time.monotonic();self.pins={};self.remaining=self.q["serialized_upper_bound_bytes"];self.copies=2
  self.paths={"full128":ROOT/"gguf-r20-r1/k128-f16.gguf","compact96":ROOT/"gguf-r20-r1/k96-f16.gguf"}
 def stage_seconds(self,name):
  left=self.task["overall_timeout_seconds"]-(time.monotonic()-self.start);need(left>0,"deadline")
  return left
 def reserve(self):return self.remaining+22*2**30+self.copies*SOURCE_SIZE
 def preflight(self,stage):
  need(time.monotonic()-self.start<self.task["overall_timeout_seconds"],"global deadline")
  need(self.root.parent.is_dir() and self.root.parent==self.root.parent.resolve() and self.root.parent.stat().st_dev==ROOT.stat().st_dev,"same volume")
  g.live_readonly(ROOT,self.reserve())
  if self.pins:g.recheck(self.pins)
  if self.cwd.exists():need(self.cwd.is_dir() and not self.cwd.is_symlink() and not list(self.cwd.iterdir()),"controlled cwd")
 def identity(self):
  files=self.inv["files"];need(self.inv.get("status")=="REVIEWED_EXACT_TRACE_RUNTIME_INVENTORY","reviewed inventory")
  self.pins=g.pin(files)
  # Full relevant loader directory inventory and exact direct dependency paths.
  dirs=[ROOT/"r20-r1/build/bin",self.runner.parent]
  for d in dirs:
   need(all(str(p) in files for p in d.iterdir() if p.is_file() and ".so" in p.name),"unlisted loadable library")
  ldd=subprocess.check_output(["/usr/bin/ldd",str(self.runner)],env=self.env,text=True,timeout=30,cwd=self.root)
  need(g.ldd_paths(ldd)==set(self.inv["ldd_paths"]) and g.ldd_paths(ldd)<=set(files),"ldd closure")
  for p,h in ((self.paths["full128"],a.SOURCE),(self.paths["compact96"],a.COMPACT),(SLICER,SLICER_SHA)):
   before=g.ident(p);need(p==p.resolve() and g.sha(p)==h and before==g.ident(p),"source identity");self.pins[str(p)]=before
  sp=importlib.util.spec_from_file_location("slicer",SLICER);s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
  self.preflight("compact_byte_oracle")
  rec=v.compare(self.paths["full128"],self.paths["compact96"],self.mask,s);need(rec["tensors_verified"]==766,"complete tensor inventory")
  w.atomic(self.root/"compact-byte-oracle.json",rec)
  self.cwd.mkdir();(self.root/"inputs").mkdir();g.recheck(self.pins)
 def build_noop(self,root):
  need(root==self.root,"root");rec=b.build(self.paths["full128"],root/"noop-artifact",[],a.SOURCE,SOURCE_SIZE,self.reserve()-SOURCE_SIZE)
  need(rec["output_sha256"]==a.SOURCE,"no-op digest")
  p=root/"noop-artifact/masked.gguf";self.paths["noop128"]=p;self.pins[str(p)]=g.ident(p);self.copies-=1
 def build_masked(self,root):
  need(root==self.root and (root/"noop-gate.json").is_file(),"no-op gate required")
  sp=importlib.util.spec_from_file_location("slicer",SLICER);s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
  patches=b.regions(self.paths["full128"],self.paths["compact96"],s,self.mask,self.bias,(48,2048,768));need(len(patches)==47,"47 biases")
  rec=b.build(self.paths["full128"],root/"masked-artifact",patches,a.SOURCE,SOURCE_SIZE,self.reserve()-SOURCE_SIZE)
  p=root/"masked-artifact/masked.gguf";need(rec["regions"]==47 and rec["output_sha256"]!=a.SOURCE,"masked digest")
  self.paths["masked128"]=p;self.pins[str(p)]=g.ident(p);self.copies-=1
 def command(self,r,dest):
  mode,raw=i.encode(r,self.inputs,self.mask);f=self.root/"inputs"/(r["run_id"].replace("/","-")+".txt")
  b.write_new(f,raw);need(g.sha(f)==a.sha(raw),"input write");self.pins[str(f)]=g.ident(f)
  left=self.task["overall_timeout_seconds"]-(time.monotonic()-self.start);need(left>0,"deadline")
  return [str(self.runner),mode,str(self.paths[r["path"]]),str(f),str(dest),"1" if r["observer"] else "0"],dict(self.env),min(left,self.task["trajectory_timeout_seconds"])
 def monitor(self,r,dest):
  g.recheck(self.pins)
  if dest.exists():
   need(dest.is_dir() and not dest.is_symlink() and all(p.is_file() and not p.is_symlink() for p in dest.iterdir()),"output path")
   need(sum(p.stat().st_size for p in dest.iterdir())<=r["upper_bound_bytes"],"trace budget")
  need(shutil.disk_usage(ROOT).free>=20*2**30,"disk reserve in-flight")
 def validate_run(self,r,dest):
  need(self.task.get("native_provenance_qualified") is True,"native provenance must be independently qualified")
  for step in r["steps"]:
   _,_,tr=t.read(dest/f"step-{step['step']}.bin",step,r["observer"],r["width"],self.mask,"full128" if r["path"]=="noop128" else r["path"])
   if r["observer"]:o.validate(tr,r["path"],step["tokens"],self.mask)
  self.remaining-=r["upper_bound_bytes"];need(self.remaining>=0,"remaining budget")
 def observer_pair(self,root,r):
  k=r["run_id"].rsplit("/",1)[0];d=root/"traces"/k
  for s in r["steps"]:
   f=f"step-{s['step']}.bin";path="full128" if r["path"]=="noop128" else r["path"]
   x=t.read(d/"off"/f,s,False,r["width"],self.mask,path);y=t.read(d/"on"/f,s,True,r["width"],self.mask,path)
   need(x[0]==y[0] and x[1].tobytes()==y[1].tobytes(),"observer drift")
 def noop_gate(self,root,q):
  result=n.compare(root/"traces",q,self.mask);w.atomic(root/"noop-gate.json",result)
 def masked_gate(self,root,q):
  # Explicit exact predecessor subset; added no-op evidence was already validated.
  result=t.compare_queue(root/"traces",self.predecessor,self.mask);w.atomic(root/"masked-gate.json",result);need(result["pass_proposed_threshold"],"physical equivalence failed")
def selftest():
 # Import and interface coverage only. No caller-supplied trust is fabricated to exercise real hooks.
 for name in ("identity","build_noop","build_masked","command","monitor","validate_run","observer_pair","noop_gate","masked_gate","preflight"):assert callable(getattr(RealHooks,name))
 print("PASS real hook import/interface; actual trusted integration/ABI/loaded runtime and live execution NOT_RUN")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
