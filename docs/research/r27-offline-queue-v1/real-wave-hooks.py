"""Preparation-only integration of future admitted real CPU mechanism hooks.
NO executable entrypoint, no actual approval or live V100 access in this batch.
Independent trust anchors, real binary/ABI/runtime inventory and actual resource
checks MUST be supplied by a separate reviewed task; do not fabricate receipts.
"""
import pathlib,sys,json,importlib.util,subprocess,os,shutil,time,re
P=pathlib.Path
def module(n,f):
 s=importlib.util.spec_from_file_location(n,P(__file__).with_name(f));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
a=module("admission","admission-contract.py");g=module("gates","runtime-gates.py");b=module("builder","masked-builder.py");t=module("trajectory","trajectory.py");i=module("input","input-binding.py");o=module("observed","observed-validation.py");n=module("noop","noop-comparator.py");w=module("wave","wave-orchestrator.py");v=module("bytes","compact-byte-verification.py");ne=module("native_evidence","native-evidence.py");bt=module("bound_trace","bound-trace.py")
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
  self.inv=json.loads(inventory_bytes)
  self.native=task["native_contract"]
  need(a.sha(a.canon(self.native))==review["native_contract_sha256"] and self.native["backend"]=="CPU_ONLY_MMAP" and self.native["fusion"]=="DISABLED","reviewed native contract")
  need(self.native["abi"]=={"F32":0,"F16":1,"I32":26,"BF16":30} and type(self.native["vocab"]) is int and self.native["vocab"]==120832,"native ABI")
  need(set(self.native["required_loaded_paths"])<=set(self.native["allowed_loaded_paths"])<=set(self.inv["files"]),"native loaded paths")
  self.bias=json.loads(bias_bytes);self.predecessor=json.loads(predecessor_bytes)
  self.runner=P(task["runner_path"]);need(self.runner.is_absolute() and self.runner==self.runner.resolve() and self.runner.is_relative_to(ROOT) and self.inv["files"].get(str(self.runner))==task["runner_sha256"],"runner pin")
  need(type(task["trajectory_timeout_seconds"]) is int and 1<=task["trajectory_timeout_seconds"]<=14400 and type(task["overall_timeout_seconds"]) is int and 1<=task["overall_timeout_seconds"]<=259200,"reviewed deadlines")
  self.start=time.monotonic();self.pins={};self.remaining=self.q["serialized_upper_bound_bytes"];self.copies=2
  self.paths={"full128":ROOT/"gguf-r20-r1/k128-f16.gguf","compact96":ROOT/"gguf-r20-r1/k96-f16.gguf"}
 def export_stage_state(self):
  return dict(pins=self.pins,remaining=self.remaining,copies=self.copies,paths={k:str(v) for k,v in self.paths.items()})
 def restore_stage_state(self,state):
  need(set(state)=={"pins","remaining","copies","paths"} and 0<=state["remaining"]<=self.remaining and 0<=state["copies"]<=self.copies,"stage state")
  self.pins={k:tuple(v) for k,v in state["pins"].items()};self.remaining=state["remaining"];self.copies=state["copies"];self.paths={k:P(v) for k,v in state["paths"].items()}
  g.recheck(self.pins)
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
  rec=v.compare(self.paths["full128"],self.paths["compact96"],self.mask,s,label_policy=v.LABEL_POLICY);need(rec["tensors_verified"]==766 and rec["source_header_sha256"]==self.task["source_header_sha256"] and rec["compact_header_sha256"]==self.task["compact_header_sha256"],"complete tensor inventory and pre-reservation header pins")
  rec.update(source_sha256=a.SOURCE,compact_sha256=a.COMPACT,mask_sha256=a.MASK,source_identity=list(g.ident(self.paths["full128"])),compact_identity=list(g.ident(self.paths["compact96"])))
  w.atomic(self.root/"compact-byte-oracle.json",rec)
  self.cwd.mkdir();(self.root/"inputs").mkdir();g.recheck(self.pins)
  return g.sha(self.root/"compact-byte-oracle.json")
 def build_noop(self,root):
  need(root==self.root,"root");rec=b.build(self.paths["full128"],root/"noop-artifact",[],a.SOURCE,SOURCE_SIZE,self.reserve()-SOURCE_SIZE)
  need(rec["output_sha256"]==a.SOURCE,"no-op digest")
  p=root/"noop-artifact/masked.gguf";self.paths["noop128"]=p;self.pins[str(p)]=g.ident(p);self.copies-=1
  return g.sha(root/"noop-artifact/receipt.json")
 def build_masked(self,root):
  need(root==self.root and (root/"noop-gate.json").is_file(),"no-op gate required")
  sp=importlib.util.spec_from_file_location("slicer",SLICER);s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
  patches=b.regions(self.paths["full128"],self.paths["compact96"],s,self.mask,self.bias,(48,2048,768));need(len(patches)==47,"47 biases")
  rec=b.build(self.paths["full128"],root/"masked-artifact",patches,a.SOURCE,SOURCE_SIZE,self.reserve()-SOURCE_SIZE)
  p=root/"masked-artifact/masked.gguf";need(rec["regions"]==47 and rec["output_sha256"]!=a.SOURCE,"masked digest")
  self.paths["masked128"]=p;self.pins[str(p)]=g.ident(p);self.copies-=1
  return g.sha(root/"masked-artifact/receipt.json")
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
  native=P(str(dest)+".native.tsv")
  if native.exists():need(native.is_file() and not native.is_symlink() and native.stat().st_size<=8<<20,"native metadata budget")
  need(shutil.disk_usage(ROOT).free>=20*2**30,"disk reserve in-flight")
 def verify_binding(self,r,dest,*,publish=False):
  need(self.task.get("native_provenance_qualified") is True,"native provenance must be independently qualified")
  native_path=P(str(dest)+".native.tsv");need(native_path.is_file() and not native_path.is_symlink() and native_path.stat().st_size<=8<<20,"native metadata")
  raw=native_path.read_bytes();measured=ne.parse(raw,r,self.native)
  # Model identity is pinned under locks by the source/build receipt; actual
  # observer buffer and loaded mapping evidence is parsed, not a caller boolean.
  path=r["path"];model_sha=a.SOURCE if path in ("full128","noop128") else a.COMPACT if path=="compact96" else json.loads((self.root/"masked-artifact/receipt.json").read_bytes())["output_sha256"]
  k=r["run_id"];f=self.root/"inputs"/(k.replace("/","-")+".txt")
  mode,expected=i.encode(r,self.inputs,self.mask);need(f.read_bytes()==expected,"exact input")
  argv=[str(self.runner),mode,str(self.paths[path]),str(f),str(dest),"1" if r["observer"] else "0"]
  argv_sha=a.sha(a.canon(argv));pd=self.root/"process"/k;pr=pd/"process.json"
  manifest=t.inventory(dest,r);ph=g.sha(pr);native_sha=measured["raw_sha256"]
  contract=dict(models={path:model_sha},inputs={k:a.sha(expected)},runner_sha256=self.task["runner_sha256"],argv={k:argv_sha},backend=self.native["backend"],fusion=self.native["fusion"],vocab=self.native["vocab"],abi=self.native["abi"],loaded_inventory_sha256=self.task["runtime_inventory_sha256"],placement_receipts={k:native_sha})
  meta=dict(run_id=k,model_sha256=model_sha,input_sha256=a.sha(expected),runner_sha256=self.task["runner_sha256"],argv_sha256=argv_sha,process_sha256=ph,backend=contract["backend"],fusion=contract["fusion"],vocab=contract["vocab"],abi=contract["abi"],loaded_inventory_sha256=contract["loaded_inventory_sha256"],placement_receipt_sha256=native_sha,observer=r["observer"],steps=r["steps"],manifest_sha256=bt.dig(manifest))
  envelope=bt.verify(dest,r,meta,contract,pr,manifest,mask=self.mask)
  expected_binding=dict(meta=meta,measured=measured,envelope=envelope,limits="Buffer and mapping evidence, not proof of actual kernel dispatch")
  if publish:w.atomic(pd/"native-binding.json",expected_binding)
  else:need(json.loads((pd/"native-binding.json").read_bytes())==expected_binding,"native binding evidence changed")
  for step in r["steps"]:
   _,_,tr=t.read(dest/f"step-{step['step']}.bin",step,r["observer"],r["width"],self.mask,"full128" if r["path"]=="noop128" else r["path"])
   if r["observer"]:o.validate(tr,r["path"],step["tokens"],self.mask)
  return expected_binding
 def validate_run(self,r,dest):
  self.verify_binding(r,dest,publish=True)
  self.remaining-=r["upper_bound_bytes"];need(self.remaining>=0,"remaining budget")
 def terminal_artifacts(self):
  # Reuse actual producer identity and immutable worker handoff, no repeat
  # weight hashing. Exact file identities must still match the completed stage.
  root=self.root;g.recheck(self.pins)
  def worker(name):
   p=root/"stages"/(name+".json");q=root/"stages"/(name+".worker.json")
   need(json.loads(p.read_bytes())["status"]=="COMPLETED","stage terminal")
   x=json.loads(q.read_bytes());need(x["status"]=="WORKER_COMPLETE","worker terminal");return x
  identity=worker("identity");need(identity["value"]==g.sha(root/"compact-byte-oracle.json"),"byte oracle producer receipt")
  for name,path,count in (("build_noop","noop128",0),("build_masked","masked128",47)):
   sub="noop-artifact" if count==0 else "masked-artifact";p=root/sub/"receipt.json";r=json.loads(p.read_bytes());x=worker(name)
   target=root/sub/"masked.gguf"
   need(x["value"]==(g.sha(p) if count==0 else [None,g.sha(p)]) and r["status"]=="BYTE_TRANSFORM_VERIFIED_NOT_FORWARD_EQUIVALENCE" and r["source_sha256"]==a.SOURCE and r["bytes"]==SOURCE_SIZE and r["regions"]==count and r["untouched_bytes_verified"] is True,"artifact producer receipt")
   need(r["output_sha256"]==a.SOURCE if count==0 else re.fullmatch(r"[0-9a-f]{64}",r["output_sha256"]) and r["output_sha256"]!=a.SOURCE,"artifact digest")
   need(x["state"]["paths"][path]==str(target) and tuple(x["state"]["pins"][str(target)])==g.ident(target),"artifact identity")
   self.paths[path]=target
  for path in ("full128","compact96"):
   target=self.paths[path];need(tuple(identity["state"]["pins"][str(target)])==g.ident(target),"source identity")
  rec=json.loads((root/"compact-byte-oracle.json").read_bytes())
  need(rec["source_sha256"]==a.SOURCE and rec["compact_sha256"]==a.COMPACT and rec["mask_sha256"]==a.MASK and rec["source_identity"]==list(g.ident(self.paths["full128"])) and rec["compact_identity"]==list(g.ident(self.paths["compact96"])),"byte oracle source binding")
  need(g.sha(SLICER)==SLICER_SHA,"exact slicer")
  sp=importlib.util.spec_from_file_location("slicer",SLICER);s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
  headers=v.header_check(self.paths["full128"],self.paths["compact96"],self.mask,s,label_policy=v.LABEL_POLICY)
  need(all(rec.get(k)==val for k,val in headers.items()),"terminal header receipt binding")
  compact=s.parse(self.paths["compact96"]);s.profile(compact,96,48,2048,768,8)
  g.recheck(self.pins);return {x["name"] for x in compact["tensors"]}
 def provenance_receipt(self,r):
  p=self.root/"process"/r["run_id"]/"native-binding.json";n=P(str(self.root/"traces"/r["run_id"])+".native.tsv")
  need(p.is_file() and n.is_file(),"native evidence")
  return dict(native_binding_sha256=g.sha(p),native_metadata_sha256=g.sha(n))
 def observer_pair(self,root,r):
  k=r["run_id"].rsplit("/",1)[0];d=root/"traces"/k
  for s in r["steps"]:
   f=f"step-{s['step']}.bin";path="full128" if r["path"]=="noop128" else r["path"]
   x=t.read(d/"off"/f,s,False,r["width"],self.mask,path);y=t.read(d/"on"/f,s,True,r["width"],self.mask,path)
   need(x[0]==y[0] and x[1].tobytes()==y[1].tobytes(),"observer drift")
 def noop_gate(self,root,q):
  result=n.compare(root/"traces",q,self.mask);w.atomic(root/"noop-gate.json",result);return g.sha(root/"noop-gate.json")
 def masked_gate(self,root,q):
  # Explicit exact predecessor subset; added no-op evidence was already validated.
  result=t.compare_queue(root/"traces",self.predecessor,self.mask);w.atomic(root/"masked-gate.json",result);need(result["pass_proposed_threshold"],"physical equivalence failed");return g.sha(root/"masked-gate.json")
def selftest():
 # Import and interface coverage only. No caller-supplied trust is fabricated to exercise real hooks.
 for name in ("identity","build_noop","build_masked","command","monitor","validate_run","observer_pair","noop_gate","masked_gate","preflight"):assert callable(getattr(RealHooks,name))
 print("PASS real hook import/interface; actual trusted integration/ABI/loaded runtime and live execution NOT_RUN")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
