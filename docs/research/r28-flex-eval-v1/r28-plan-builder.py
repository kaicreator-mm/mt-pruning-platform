"""Build an R28 flex plan on the V100 from a candidate spec. Hashes each candidate
model fully (no inference). Usage:
  python -I -B r28-plan-builder.py <spec.json> <out plan.json> <wave.py>
spec.json: {"run_root": "...", "controller": "...", "require_pinned_runtime": true,
            "candidates": [{"name":..., "path":..., "n_cpu_moe":0, "ctx":2048,
                            "binary":"...", "extra_args":[...], "ld_library_path":"..."}]}
"""
import hashlib,json,pathlib,sys,time
P=pathlib.Path
spec=json.loads(P(sys.argv[1]).read_bytes());out=P(sys.argv[2]);wave=P(sys.argv[3])
def sha_file(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
base={}
for src in ("/opt/mt-pruning/r27-direct-dev156-v1/plan.json","/opt/mt-pruning/r27-direct-k64-dev78-v1/plan.json"):
 for n,m in json.loads(P(src).read_bytes())["models"].items():base[n]=dict(path=m["path"],bytes=m["bytes"],sha256=m["sha256"],stat=m["stat"])
models=[]
for c in spec["candidates"]:
 p=P(c["path"]);st=p.stat();t=time.time();d=sha_file(p)
 models.append(dict(name=c["name"],path=str(p),bytes=st.st_size,sha256=d,stat=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns],n_cpu_moe=c.get("n_cpu_moe",0),ctx=c.get("ctx",2048),batch=c.get("batch",512),binary=c.get("binary","/home/cc/.cache/mt-pruning/r20-r1/build/bin/llama-server"),extra_args=c.get("extra_args",[]),ld_library_path=c.get("ld_library_path"),env=c.get("env",{}),note=c.get("note","")))
 print("hashed",c["name"],st.st_size,d[:12],"%.0fs"%(time.time()-t),flush=True)
now=int(time.time())
plan=dict(scope="R28_FLEX_PANEL78_RESEARCH",controller=spec.get("controller","LOCAL_AGENT_IMPLEMENTER_AND_EXPERIMENT_CONTROLLER"),issued_epoch=now,expires_epoch=now+30*86400,max_requests=78*len(models),maximum_attempts=1,limits="research comparison only; no G4/G5 qualification or formal quality claim",panel_sha256="116041fcf78fb09792d90a0ccc0f092917a36d330559554297011ccfef5bbca3",driver_sha256=sha_file(wave),run_root=spec["run_root"],require_pinned_runtime=spec.get("require_pinned_runtime",True),min_mem_bytes=spec.get("min_mem_bytes",30*2**30),baseline_models=base,models=models)
raw=json.dumps(plan,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
with out.open("xb") as f:f.write(raw)
print("PLAN_SHA256",hashlib.sha256(raw).hexdigest(),"bytes",len(raw))
