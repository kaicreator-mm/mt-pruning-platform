"""One finite CPU-router CUDA diagnostic; reuses completed CPU48 and failed CUDA36 artifacts.
No model build, calibration, new mask, default-fusion claim, or automatic retry.
Actual launch requires exact independent G2 terminal + G3 task receipt.
"""
import pathlib,json,hashlib,importlib.util,os,sys,time,subprocess,shutil,sqlite3,re
P=pathlib.Path
BASE=P("/opt/mt-pruning/r27-label-successor/package")
HERE=P(__file__).resolve().parent
ROOT=P("/home/cc/.cache/mt-pruning")
CPU=ROOT/"r27-mechanism-runs-v1/r27cpu48-label-20261130T182737Z-9d21186b"
IMM=P("/opt/mt-pruning/r27-immutable/inputs")
SCOPE="R27_G3_CPU_ROUTER_CUDA4_DIAGNOSTIC"
HEAD="6b0055d554c253c68a0b3983bc67c8a4041504d6"
TREE="ad557ed2d30b6b104e467ce3e59612e49c60c4e1"
DIRS=("zh-my","my-zh")
PREV=ROOT/"r27-mechanism-runs-v1/r27-g3-unfused-20261130T192248Z"
FAILED_SHA="6862c9d59c4b9c4ca022921302c360d8a2b90814b2799034a726980141e3f52f"
GATE_SHA="17a4b74c934d073fabcab463eb9d32d6d48d9fe4b358476a9798d5baa9949346"
def need(v,m):
 if not v:raise ValueError(m)
def sha(p):
 h=hashlib.sha256()
 with P(p).open("rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
def dig(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def mod(n,f):
 s=importlib.util.spec_from_file_location(n,BASE/f);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def save(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
def matrix(q):
 need(q["trajectories"]==36 and q["step_files"]==384 and q["token_positions"]==5310,"exact predecessor coverage")
 runs={r["run_id"]:r for r in q["runs"]}
 ordered=[runs[f"{path}/{d}/on"] for d in DIRS for path in ("masked128","compact96")]
 need(len(runs)==36 and len(ordered)==4,"four diagnostic trajectories")
 return ordered
def launch_summary(raw):
 # M1 observer logs real runtime API calls; not proof of a specific fused kernel.
 calls=[];summary=[]
 for line in raw.splitlines():
  if line.startswith(b"R27_CUDA_LAUNCH "):
   m=re.fullmatch(rb"R27_CUDA_LAUNCH serial=(\d+) api=\S+ module=(\S+) symbol=\S+ function=\S+ grid=\d+,\d+,\d+ block=\d+,\d+,\d+ rc=(\d+)",line)
   need(m is not None,"CUDA launch log");calls.append((int(m[1]),m[2],int(m[3])))
  elif line.startswith(b"R27_CUDA_LAUNCH_SUMMARY "):
   summary.append(re.fullmatch(rb"R27_CUDA_LAUNCH_SUMMARY total=(\d+) failures=(\d+) resolved=([01](?:,[01]){4})",line))
 need(len(summary)==1 and summary[0] is not None and calls,"actual CUDA launches")
 s=summary[0];need(int(s[1])==len(calls) and int(s[2])==0 and all(rc==0 for _,_,rc in calls),"successful launch coverage")
 need(sorted(i for i,_,_ in calls)==list(range(1,len(calls)+1)),"launch sequence")
 gg=sum(mod.startswith(b"libggml-cuda.so") for _,mod,_ in calls);need(gg>0,"actual ggml CUDA dispatch")
 return dict(launches=len(calls),ggml_cuda_launches=gg,failures=0,resolved=s[3].decode())
def verify_review(plan_sha,comment):
 # The administrator may invoke exactly once only after this actual independent
 # review is written. The existing G2 source tuple must remain current.
 env={"HOME":"/home/cc","PATH":"/usr/bin:/bin","LANG":"C","HTTPS_PROXY":"http://192.168.100.10:10808","HTTP_PROXY":"http://192.168.100.10:10808","GH_NO_TELEMETRY":"1","GH_NO_UPDATE_NOTIFIER":"1"}
 def gh(path):return json.loads(subprocess.check_output(["/usr/bin/gh","api","repos/kaicreator-mm/mt-pruning-platform/"+path],env=env,timeout=30))
 c=gh("issues/comments/"+str(comment));need(c["id"]==comment and c["user"]["login"]=="kaicreator-mm","review identity")
 blocks=re.findall(r"```json\n(.*?)\n```",c["body"],re.S);need(len(blocks)==1,"canonical independent review")
 v=json.loads(blocks[0]);need(v["kind"]=="G3_ROUTER_REVIEW" and v["scope"]==SCOPE and v["plan_sha256"]==plan_sha and v["independent"] is True and v["revoked"] is False and v["g2_terminal_accepted"] is True and v["cuda36_failure_accepted"] is True and v["verdict"]=="ACCEPT_SCOPED_CPU_ROUTER_CUDA4_DIAGNOSTIC" and v["max_trajectories"]==4 and v["head"]==HEAD and v["tree"]==TREE,"exact scoped review")
 p=gh("pulls/5");cmt=gh("git/commits/"+HEAD)
 need(p["state"]=="open" and not p["merged"] and p["head"]["sha"]==HEAD and cmt["tree"]["sha"]==TREE,"current exact CPU source")
 return dict(comment=comment,body_sha256=hashlib.sha256(c["body"].encode()).hexdigest(),review_sha256=dig(v),updated_at=c["updated_at"])
def execute(plan_sha,review_id):
 need(os.geteuid()==995 and os.getegid()==993 and not os.getgroups(),"existing dedicated identity")
 plan=HERE/"plan.json";need(sha(plan)==plan_sha,"exact plan");p=json.loads(plan.read_bytes())
 need(p["scope"]==SCOPE and p["head"]==HEAD and p["tree"]==TREE and p["g2_complete_sha256"]==sha(CPU/"complete.json") and p["issued_epoch"]<=time.time()<=p["expires_epoch"],"completed predecessor and fresh plan")
 need(all(x.stat().st_uid==0 and not os.access(x,os.W_OK) for x in (HERE,plan,P(__file__),HERE/"runner",HERE/"cuda-launch-trace.so")),"immutable execution snapshot")
 need(sha(P(__file__))==p["driver_sha256"] and sha(HERE/"runner") == p["runner_sha256"] and sha(HERE/"cuda-launch-trace.so")==p["launch_observer_sha256"],"exact G3 executable bytes")
 for n,h in p["package_files"].items():need(sha(BASE/n)==h,"reviewed dependency "+n)
 rev=verify_review(plan_sha,review_id)
 t=mod("trajectory","trajectory.py");n=mod("native","native-evidence.py");o=mod("observed","observed-validation.py")
 w=mod("wave","wave-orchestrator.py");s=mod("supervisor","supervised-wave.py");g=mod("runtime","runtime-gates.py");i=mod("binding","input-binding.py")
 qb=(BASE/"queue.json").read_bytes();need(hashlib.sha256(qb).hexdigest()==p["queue_sha256"],"queue")
 q=json.loads(qb);runs=matrix(q);need(sum(r["upper_bound_bytes"] for r in runs)==p["trace_bytes"] and p["max_trajectories"]==4,"exact diagnostic budget")
 mask=json.loads((IMM/"selection.json").read_bytes())["candidates"]["96"]["kept"];need(dig(mask)==p["mask_sha256"],"mask")
 inputs=i.real_bind(*[(IMM/name).read_bytes() for name in ("panel.json","teacher-journal.jsonl","mechanism-freeze.json")])
 runroot=P(p["run_root"]);need(runroot.parent==ROOT/"r27-mechanism-runs-v1" and not runroot.exists(),"single fresh attempt root")
 locks=[ROOT/"r23-admissions"/name for name in ("pipeline.lock","batch.lock")]
 with w.locks(locks) as held:
  need([(x.stat().st_dev,x.stat().st_ino) for x in locks]==[(64512,8278004),(64512,8276097)],"original locks")
  # G2 source/compact/masked content hashes accepted by predecessor. Reuse exact
  # file identities instead of reading 166 GB again; no model writes.
  def pinned():
   held()
   for path,ident in p["model_identities"].items():need(list(g.ident(P(path)))==ident,"model identity changed")
  pinned()
  need(sha(PREV/"failed.json")==FAILED_SHA and sha(PREV/"masked-gate.json")==GATE_SHA and not (PREV/"complete.json").exists(),"exact preserved failed predecessor")
  inventory=IMM/"runtime-inventory.json";need(sha(inventory)==p["runtime_inventory_sha256"],"accepted runtime inventory")
  g.recheck({k:tuple(v) for k,v in json.loads(inventory.read_bytes())["file_identities"].items()})
  g.live_readonly(ROOT,p["minimum_disk_bytes"])
  with sqlite3.connect("file:/var/lib/mt-pruning-authority/r27-mechanism.sqlite?mode=ro&immutable=1",uri=True) as db:
   need(db.execute("SELECT state FROM runs WHERE scope=?",("R27_CPU48_PINNED_LABEL_SUCCESSOR_SINGLE_ATTEMPT",)).fetchone()==("COMPLETE",),"CPU terminal registry")
  # New directory is the one-shot durable reservation. Never remove/reset it.
  runroot.mkdir(mode=0o700);save(runroot/"admission.json",dict(plan_sha256=plan_sha,review=rev,scope=SCOPE))
  for name in ("traces","process","inputs"):(runroot/name).mkdir()
  start=time.monotonic();records={};remaining=p["trace_bytes"]
  try:
   for r in runs:
    pinned();left=p["overall_timeout_seconds"]-(time.monotonic()-start);need(left>0,"overall deadline")
    g.live_readonly(ROOT,20*2**30+remaining)
    k=r["run_id"];dest=runroot/"traces"/k;dest.parent.mkdir(parents=True,exist_ok=True)
    pd=runroot/"process"/k;pd.parent.mkdir(parents=True,exist_ok=True)
    mode,raw=i.encode(r,inputs,mask);f=runroot/"inputs"/(k.replace("/","-")+".txt")
    with f.open("xb") as file:file.write(raw)
    need(raw==(CPU/"inputs"/f.name).read_bytes(),"same CPU token input")
    argv=[str(HERE/"runner"),mode,p["models"][r["path"]],str(f),str(dest),"1" if r["observer"] else "0"]
    peak=[0];last=[0.]
    def monitor():
     held()
     if dest.exists():need(sum(x.stat().st_size for x in dest.iterdir())<=r["upper_bound_bytes"],"trace budget")
     need(shutil.disk_usage(ROOT).free>=20*2**30,"disk reserve")
     if time.monotonic()-last[0]>=2:
      used=int(subprocess.check_output(["/usr/bin/nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True,timeout=5).strip())
      peak[0]=max(peak[0],used);last[0]=time.monotonic();need(used<=p["gpu_limit_mib"],"GPU memory limit")
    proc=s.run(argv,pd,p["environment"],min(left,p["trajectory_timeout_seconds"]),preflight=pinned,monitor=monitor,max_log_bytes=p["per_run_log_bytes"])
    need(proc["status"]=="EXIT_ZERO" and proc["exit_code"]==0,"CUDA trajectory exit")
    mp=P(str(dest)+".native.tsv");need(mp.stat().st_size<=8<<20,"native metadata bound")
    rawmeta=mp.read_bytes();measured=n.parse(rawmeta,r,p["native_contract"])
    need("CUDA0" in measured["buffer_names"],"actual mixed CUDA placement")
    router_buffers=[line.split("\t") for line in rawmeta.decode().splitlines() if line.startswith("BUFFER\t") and line.split("\t")[2].startswith("ffn_moe_logits-")]
    need(len(router_buffers)==47*len(r["steps"]),"router capture coverage")
    placements={buf:sum(z[3]==buf for z in router_buffers) for buf in sorted({z[3] for z in router_buffers})}

    dispatch=launch_summary((pd/"stderr.log").read_bytes())
    manifest=t.inventory(dest,r)
    for step in r["steps"]:
     nv,_,tr=t.read(dest/f"step-{step['step']}.bin",step,r["observer"],r["width"],mask,r["path"])
     need(nv==120832,"vocab"); 
     if r["observer"]:o.validate(tr,r["path"],step["tokens"],mask)
    remaining-=r["upper_bound_bytes"]
    records[k]=dict(router_buffers=placements,files=manifest,native=measured,dispatch=dispatch,gpu_peak_mib=peak[0],argv=argv,input_sha256=sha(f),process_sha256=sha(pd/"process.json"))
    save(pd/"accepted-output.json",records[k])
    print("COMPLETED",k,"GPU_PEAK_MIB",peak[0],"LAUNCHES",dispatch["launches"],flush=True)
   pinned();need(remaining==0,"budget exhausted exactly")
   result=compare_pairs(runroot,q,mask,t,records)
   save(runroot/"diagnostic.json",result)
   save(runroot/"complete.json",dict(status="CPU_ROUTER_CUDA4_DIAGNOSTIC_COMPLETE_NOT_EQUIVALENCE_ACCEPTANCE",plan_sha256=plan_sha,records=records,diagnostic_sha256=sha(runroot/"diagnostic.json")))
  except BaseException as exc:
   save(runroot/"failed.json",dict(status="STOPPED_PRESERVED",completed_runs=len(records),error=type(exc).__name__+":"+str(exc)));raise
def compare_pairs(root,q,mask,t,records):
 # No new full128 reference: use existing unchanged profile as descriptive baseline.
 # These four observed runs cannot qualify the full GPU path or observer drift.
 runs={r["run_id"]:r for r in q["runs"]};out={}
 for d in DIRS:
  keys=[f"{k}/{d}/on" for k in ("masked128","compact96")]
  sums=dict(rows=0,set_mismatches=0,order_mismatches=0,weight_max_abs=0.,max_abs=0.,max_nmse=0.,argmax_mismatches=0,layer1_router_max_abs=0.)
  for st in runs[keys[0]]["steps"]:
   vals=[];name=f"step-{st['step']}.bin"
   for k in keys:
    f=root/"traces"/k/name;need(t.sha(f)==records[k]["files"][name],"actual trace hash")
    vals.append(t.read(f,st,True,runs[k]["width"],mask,runs[k]["path"]))
   a,b=vals;n=st["tokens"];need(a[0]==b[0]==120832,"vocab")
   rr=t.compare_routes(a[2],a[2],b[2],n,mask);m=t.metric(a[1],b[1],n,a[0])
   for key in ("rows","set_mismatches","order_mismatches"):sums[key]+=rr[key]
   sums["weight_max_abs"]=max(sums["weight_max_abs"],rr["weight_max_abs"])
   for key in ("max_abs","max_nmse"):sums[key]=max(sums[key],m[key])
   sums["argmax_mismatches"]+=m["argmax_mismatches"]
   x=a[2]["ffn_moe_logits-1"];y=b[2]["ffn_moe_logits-1"];keep=mask["1"]
   sums["layer1_router_max_abs"]=max(sums["layer1_router_max_abs"],max(abs(x[j*128+i]-y[j*96+k]) for j in range(n) for k,i in enumerate(keep)))
  sums["within_existing_numeric_limits"]=sums["set_mismatches"]==sums["order_mismatches"]==sums["argmax_mismatches"]==0 and sums["weight_max_abs"]<=1e-6 and sums["max_abs"]<=1e-3 and sums["max_nmse"]<=1e-6
  out[d]=sums
 return dict(status="TWO_DIRECTION_DIAGNOSTIC_ONLY",directions=out,actual_router_buffers={k:v["router_buffers"] for k,v in records.items()},limitations="Observer on only. No full path, default fusion, quality or mechanism acceptance. Actual CPU routing placement must be established from buffer and scheduler records.")
def selftest(queue):
 runs=matrix(json.loads(P(queue).read_bytes()));assert len(runs)==4
 a=b"R27_CUDA_LAUNCH serial=1 api=cudaLaunchKernel module=libggml-cuda.so.1 symbol=- function=0x1 grid=1,1,1 block=1,1,1 rc=0\nR27_CUDA_LAUNCH_SUMMARY total=1 failures=0 resolved=1,1,1,1,1\n"
 assert launch_summary(a)["ggml_cuda_launches"]==1
 try:launch_summary(a.replace(b"rc=0",b"rc=1"))
 except ValueError:pass
 else:raise AssertionError("failed launch accepted")
 print("PASS exact 4-run diagnostic order, actual launch-record consumer fixture; no model execution")
if __name__=="__main__":
 if len(sys.argv)==3 and sys.argv[1]=="--selftest":selftest(sys.argv[2])
 elif len(sys.argv)==4 and sys.argv[1]=="--execute":execute(sys.argv[2],int(sys.argv[3]))
 else:raise SystemExit("only reviewed exact execution or offline selftest")
