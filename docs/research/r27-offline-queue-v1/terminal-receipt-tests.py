"""Narrow terminal regression: synthetic gate structure only, never native admission."""
import importlib.util,pathlib,json,copy,sys,tempfile
P=pathlib.Path
def module(n,f):
 s=importlib.util.spec_from_file_location(n,P(__file__).with_name(f));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
e=module("entry","canonical-entry.py");w=module("wave","wave-orchestrator.py")
def need(v,m):
 if not v:raise AssertionError(m)
def reject(fn):
 try:fn()
 except (ValueError,KeyError,FileNotFoundError):return
 raise AssertionError("malformed evidence accepted")
def selftest():
 qb=(P(__file__).with_name("successor-queue.json")).read_bytes();q=json.loads(qb)
 records={r["run_id"]:dict(files={f"step-{s['step']}.bin":"a"*64 for s in r["steps"]}) for r in q["runs"]}
 def man(paths):return {r["run_id"]:records[r["run_id"]]["files"] for r in q["runs"] if r["path"] in paths}
 no=dict(status="EXACT_FORWARD_NOOP_COMPARISON_NOT_INDEPENDENT_ACCEPTANCE",positions=885,steps=64,route_rows=41595,manifest=man({"full128","noop128"}))
 steps=[]
 for r in q["runs"]:
  if r["path"]!="full128" or not r["observer"]:continue
  for st in r["steps"]:
   steps.append(dict(direction=r["row"]["direction"],step=st,route=dict(rows=47*st["tokens"],changed=1,set_mismatches=0,order_mismatches=0,weight_max_abs=0.),logits=dict(max_abs=0.,max_nmse=0.,argmax_mismatches=0),threshold_pass=True))
 ma=dict(status="DIAGNOSTIC_COMPARISON_NOT_INDEPENDENT_ACCEPTANCE",route_rows=41595,changed=len(steps),steps=steps,pass_proposed_threshold=True,manifest=man({"full128","masked128","compact96"}))
 names={f"fixture-tensor-{i}" for i in range(766)};by=dict(status="ALL_TENSOR_BYTES_VERIFIED_NOT_FORWARD_EQUIVALENCE",metadata_equal_except_expert_count=False,metadata_policy=e.LABEL_POLICY,source_header_sha256=e.SOURCE_HEADER_SHA256,compact_header_sha256=e.COMPACT_HEADER_SHA256,tensor_descriptors_verified=766,metadata_label_differences={
 "general.name":{"source":"08ae9acea91abe265c6236e757e49d8851e1ce06","compact":"K96"},
 "general.size_label":{"source":"128x1.9B","compact":"96x1.9B"},
 "general.finetune":{"source_type":8,"source_raw_sha256":e.FINETUNE_RAW_SHA256,"compact":"ABSENT"}},tensors_verified=766,tensor_sha256={n:"b"*64 for n in names})
 e.gate_evidence(q,records,no,ma,by,names)
 for a,b,c in ((dict(no,manifest={}),ma,by),(no,dict(ma,manifest={}),by),(no,ma,dict(by,tensor_sha256={})),(no,dict(ma,steps=steps[:-1]),by),(no,dict(ma,changed=0),by),(no,dict(ma,steps=[dict(steps[0],logits=dict(max_abs=1.,max_nmse=0.,argmax_mismatches=0))]+steps[1:]),by)):
  reject(lambda:e.gate_evidence(q,records,a,b,c,names))
 for field,value in (("source_header_sha256","0"*64),("compact_header_sha256","0"*64),("metadata_policy","EXPERT_COUNT_ONLY"),("tensor_descriptors_verified",765),("metadata_equal_except_expert_count",True)):
  reject(lambda:e.gate_evidence(q,records,no,ma,dict(by,**{field:value}),names))
 for field in ("source_header_sha256","compact_header_sha256"):
  bad=dict(by);bad.pop(field);reject(lambda:e.gate_evidence(q,records,no,ma,bad,names))
 for key,field,value in (("general.name","compact","Other"),("general.finetune","source_raw_sha256","0"*64)):
  bad=copy.deepcopy(by);bad["metadata_label_differences"][key][field]=value
  reject(lambda:e.gate_evidence(q,records,no,ma,bad,names))
 with tempfile.TemporaryDirectory() as d:
  p=P(d).resolve();locks=[p/"a.lock",p/"b.lock"]
  for f in locks:f.touch()
  root=p/"run";out=w.run(qb,root,locks,w.Fake(p))
  assert e.validate_terminal(root,out,w.PIN,qb)["runs"]==48
  # Same counterexample class as #15: arbitrary, locally hashed fake
  # native/gate receipts must not satisfy real completion.
  for k,rec in out["records"].items():
   pd=root/"process"/k;dest=root/"traces"/k
   f=pd/"native-binding.json";f.write_text("{}");m=P(str(dest)+".native.tsv");m.write_text("invalid")
   rec.update(native_binding_sha256=e.sha(f),native_metadata_sha256=e.sha(m))
  for n,v in (("noop-gate.json",dict(no,manifest={})),("masked-gate.json",dict(ma,manifest={})),("compact-byte-oracle.json",dict(by,tensor_sha256={}))):
   (root/n).write_bytes(w.canon(v))
  out["gate_sha256"]={n:e.sha(root/n) for n in ("noop-gate.json","masked-gate.json","compact-byte-oracle.json")}
  (root/"complete.json").write_bytes(w.canon(out))
  reject(lambda:e.validate_terminal(root,out,w.PIN,qb,require_native=True))
  class GateFixture:
   def __init__(self):self.root=root
   def terminal_artifacts(self):return names
  # Even with a fixture providing a structural artifact contract, missing
  # manifests cannot pass. No fixture claims real binding or runtime.
  reject(lambda:e.validate_terminal(root,out,w.PIN,qb,require_native=True,native_hooks=GateFixture()))
  # Build structurally correct gate manifests and locally consistent stage
  # handoffs, then exercise the real binding reader on invalid native content.
  actual_records=out["records"]
  def realman(paths):return {r["run_id"]:actual_records[r["run_id"]]["files"] for r in q["runs"] if r["path"] in paths}
  for n,v in (("noop-gate.json",dict(no,manifest=realman({"full128","noop128"}))),("masked-gate.json",dict(ma,manifest=realman({"full128","masked128","compact96"}))),("compact-byte-oracle.json",by)):
   (root/n).write_bytes(w.canon(v))
  out["gate_sha256"]={n:e.sha(root/n) for n in out["gate_sha256"]}
  def worker(name,value):
   (root/"stages"/(name+".json")).write_bytes(w.canon(dict(status="COMPLETED")))
   (root/"stages"/(name+".worker.json")).write_bytes(w.canon(dict(status="WORKER_COMPLETE",value=value)))
  for stage,n in (("noop_gate","noop-gate.json"),("masked_gate","masked-gate.json")):worker(stage,[None,out["gate_sha256"][n]])
  worker("gate-hashes",out["gate_sha256"])
  for k,rec in actual_records.items():
   (root/"process"/k/"accepted-output.json").write_bytes(w.canon(rec));worker("validate-"+k.replace("/","-"),rec)
  (root/"complete.json").write_bytes(w.canon(out))
  h=module("real","real-wave-hooks.py")
  class BindingFixture(h.RealHooks):
   def __init__(self):self.root=root;self.task={"native_provenance_qualified":True};self.native={}
   def terminal_artifacts(self):return names
  try:e.validate_terminal(root,out,w.PIN,qb,require_native=True,native_hooks=BindingFixture())
  except ValueError as exc:assert "unknown native metadata" in str(exc),str(exc)
  else:raise AssertionError("malformed native binding accepted")
 print("PASS exact synthetic gate structure, six original and nine label/header gate negatives, full 48/512 ordinary fixture and locally hashed malformed native terminal rejected")
if __name__=="__main__":
 assert sys.argv[1:]==["--selftest"];selftest()
