"""Bind each binary output to a reviewed native process/placement envelope.
No actual ABI, placement, or loaded-module claim in synthetic selftest."""
import hashlib,json,pathlib,struct,sys,tempfile,importlib.util
P=pathlib.Path
def need(v,m):
 if not v:raise ValueError(m)
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def dig(x):return hashlib.sha256(canon(x)).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
sp=importlib.util.spec_from_file_location("trajectory",P(__file__).with_name("trajectory.py"));t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
def verify(directory,run,meta,contract,process_receipt,manifest,*,mask=None):
 need(meta["run_id"]==run["run_id"] and meta["model_sha256"]==contract["models"][run["path"]] and meta["input_sha256"]==contract["inputs"][run["run_id"]],"run binding")
 need(meta["runner_sha256"]==contract["runner_sha256"] and meta["argv_sha256"]==contract["argv"][run["run_id"]] and meta["process_sha256"]==sha(process_receipt),"process binding")
 need(meta["backend"]==contract["backend"]=="CPU_ONLY_MMAP" and meta["fusion"]==contract["fusion"]=="DISABLED" and meta["vocab"]==contract["vocab"] and meta["abi"]==contract["abi"],"runtime ABI/placement")
 need(meta["loaded_inventory_sha256"]==contract["loaded_inventory_sha256"] and meta["placement_receipt_sha256"]==contract["placement_receipts"][run["run_id"]],"loaded closure and placement evidence")
 need(meta["observer"]==run["observer"] and meta["steps"]==run["steps"],"coverage")
 need(meta["manifest_sha256"]==dig(manifest) and set(manifest)=={f"step-{s['step']}.bin" for s in run["steps"]},"manifest")
 need({p.name for p in directory.iterdir()}==set(manifest),"exact output inventory")
 for s in run["steps"]:
  name=f"step-{s['step']}.bin";p=directory/name
  need(p.is_file() and not p.is_symlink() and sha(p)==manifest[name],"step substitution")
  with p.open("rb") as f:
   header=f.read(20);need(len(header)==20,"header")
   magic,pos,n,nv,c=struct.unpack("<Iiiii",header)
   need((magic,pos,n,nv,c)==(0x52323731,s["position"],s["tokens"],contract["vocab"],330 if run["observer"] else 0),"exact native shape/ABI")
  nv,_,_=t.read(p,s,run["observer"],run.get("width",128),mask or {},"full128" if run["path"]=="noop128" else run["path"])
  need(nv==contract["vocab"] and sha(p)==manifest[name],"full trace identity")
 proc=json.loads(process_receipt.read_bytes());need(proc["status"]=="EXIT_ZERO" and type(proc.get("exit_code")) is int and proc["exit_code"]==0 and proc.get("argv_sha256")==meta["argv_sha256"],"process exit/command")
 return dict(status="BOUND_OUTPUT_ENVELOPE_VERIFIED",binding_sha256=dig(meta))
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=P(d);run=dict(run_id="full128/zh-my/off",path="full128",observer=False,steps=[dict(step=0,position=0,tokens=1)])
  (p/"step-0.bin").write_bytes(struct.pack("<Iiiii",0x52323731,0,1,3,0)+struct.pack("<3f",1,2,3));pr=p.parent/(p.name+"-process.json");pr.write_text(json.dumps(dict(status="EXIT_ZERO",exit_code=0,argv_sha256="a"*64)))
  k=run["run_id"];h="a"*64;abi={"F32":0,"I32":26,"F16":1,"BF16":30}
  c=dict(models={"full128":h},inputs={k:h},runner_sha256=h,argv={k:h},backend="CPU_ONLY_MMAP",fusion="DISABLED",vocab=3,abi=abi,loaded_inventory_sha256=h,placement_receipts={k:h})
  man={"step-0.bin":sha(p/"step-0.bin")}
  m=dict(run_id=k,model_sha256=h,input_sha256=h,runner_sha256=h,argv_sha256=h,process_sha256=sha(pr),backend=c["backend"],fusion=c["fusion"],vocab=3,abi=abi,loaded_inventory_sha256=h,placement_receipt_sha256=h,observer=False,steps=run["steps"],manifest_sha256=dig(man))
  assert verify(p,run,m,c,pr,man)["status"].startswith("BOUND")
  for field,value in (("vocab",4),("backend","CUDA"),("abi",{}),("input_sha256","b"*64),("placement_receipt_sha256","b"*64)):
   try:verify(p,run,dict(m,**{field:value}),c,pr,man)
   except ValueError:pass
   else:raise AssertionError("substituted metadata")
  original=(p/"step-0.bin").read_bytes()
  for extra in (True,False):
   if extra:(p/"extra").write_bytes(b"x");mm=man;meta=m
   else:
    (p/"extra").unlink();(p/"step-0.bin").write_bytes(original[:20]);mm={"step-0.bin":sha(p/"step-0.bin")};meta=dict(m,manifest_sha256=dig(mm))
   try:verify(p,run,meta,c,pr,mm)
   except ValueError:pass
   else:raise AssertionError("extra/truncated accepted")
  (p/"step-0.bin").write_bytes(original);pr.write_text(json.dumps(dict(status="EXIT_ZERO",exit_code=99,argv_sha256=h)))
  try:verify(p,run,dict(m,process_sha256=sha(pr)),c,pr,man)
  except ValueError:pass
  else:raise AssertionError("nonzero exit accepted")
  (p/"step-0.bin").write_bytes(b"wrong")
  try:verify(p,run,m,c,pr,man)
  except ValueError:pass
  else:raise AssertionError("substituted step")
 print("PASS exact trace envelope and six substitution/ABI/placement negatives; actual runner-produced provenance NOT_RUN")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
