"""R28 flexible panel evaluation: same frozen 78-request DEV panel, same pinned greedy
protocol/scorer, but server profile and model identity come from the plan. Replays the
completed DEV156 + K64 raw rows as baseline (no inference). One fresh run root, serial
models, original locks, no retry. Research comparison only, no formal quality claim.
Usage: python -I -B r28-flex-wave.py --execute <plan.json> <plan_sha>
"""
import hashlib,importlib.util,json,os,pathlib,sys,fcntl,subprocess,shutil,time,socket,threading,collections
from urllib.request import urlopen
from urllib.error import HTTPError,URLError
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning");HERE=P(__file__).resolve().parent
SNAP=P("/opt/mt-pruning/r27-direct-dev156-v1")
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
PANEL="116041fcf78fb09792d90a0ccc0f092917a36d330559554297011ccfef5bbca3"
PINS={"driver":"5239d0e66e31d188a063ac036f3e3a8d03cd1cbd0d407b83827ae8f4fb0f9c24","completion":"f1e766db6df1335185ea37f531f4d0fc1f22fca8069d0faa60d32a3a6be383b4","score":"6c216472a38ef01526fae45d08fadd93976c31fb84a505fd8d46f1cb301fd954"}
BINS=None  # loaded from the pinned driver module (d.BINS) in run(); never hand-copied
BASE={"dev156":("r27-direct-dev156-1796071914","721c6371a7fc7ad823f98188097ea9e941b61d542948167d7963693bf20e20cd",156,"DIRECT_PHYSICAL_DEV156_COMPLETE_NOT_QUALITY_ACCEPTANCE",("128","96")),"k64":("r27-direct-k64-dev78-1796072649","a18f6edb59d5bfac032d8af72eac73ac8f7bcd6861cdadca9c136e75174fb886",78,"DIRECT_PHYSICAL_K64_DEV78_COMPLETE_NOT_QUALITY_ACCEPTANCE",("64",))}
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def save(p,x):
 with p.open("xb") as f:f.write(canon(x));f.flush();os.fsync(f.fileno())
def file_sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def module(k):
 p=SNAP/("r21-native-greedy-"+k+".py");need(sha(p.read_bytes())==PINS[k],"pinned "+k)
 s=importlib.util.spec_from_file_location(k,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def rows(panel,proto):
 g=panel["groups"];rr=panel["rows"]
 need(len(g)==len(set(g))==12 and len(rr)==len({r["id"] for r in rr})==72 and {(r["group"],r["direction"]) for r in rr}=={(x,d) for x in g for d in DIRS},"exact paired dev matrix")
 for r in rr:need(r["flores_split"]=="dev" and r["split"]=="calibration" and proto.body(r["prompt_ids"]),"dev row")
 return rr+[next(r for r in rr if r["direction"]==d) for d in DIRS]
class Counted:
 def __init__(self,p,rr):self.p=p;self.rr=rr;self.sent=0
 def body(self,ids):return self.p.body(ids)
 def request_once(self,port,q,log,timeout,capture_dir):
  need(self.sent<len(self.rr) and q==self.p.body(self.rr[self.sent]["prompt_ids"]) and capture_dir.name==f"request-{self.sent:03d}","exact request order/count")
  self.sent+=1
  return self.p.request_once(port,q,log,timeout,capture_dir)
def server_cmd(m,binary):
 cmd=[str(binary),"--model",m["path"],"--n-gpu-layers",str(m.get("n_gpu_layers",99)),"--n-cpu-moe",str(m["n_cpu_moe"]),"--ctx-size",str(m.get("ctx",2048)),"--batch-size",str(m.get("batch",512)),"--threads","16","--parallel","1","--cache-type-k","f16","--cache-type-v","f16","--no-warmup","--host","127.0.0.1","--port","PORT","--log-verbosity",str(m.get("log_verbosity",2147483647)),"--temp","0","--top-k","1","--top-p","1","--seed","0","--n-predict","640",*[str(a) for a in m.get("extra_args",[])]]
 return cmd
def validate(root,m,rr,p,sc):
 raw=(root/"runs.jsonl").read_bytes();j=list(map(json.loads,raw.splitlines()));c=json.loads((root/"complete.json").read_bytes());rp=json.loads((root/"run-plan.json").read_bytes());props=json.loads((root/"props.json").read_bytes())
 need(len(j)==len(rr)==c["requests"]==78 and c["unique_ids"]==72 and c["journal_sha256"]==sha(raw) and rp["actual_model_sha256"]==m["sha256"] and rp["model_full_hash_rechecked"] is True and props["model_path"]==m["path"],"native run receipt")
 seen={}
 for i,(r,x) in enumerate(zip(j,rr)):
  v=sc.verify_row(p,root,r,x,i,m["sha256"],(m["path"],props.get("model_alias")))
  need(r["repeat"]==(r["id"] in seen),"repeat marker")
  if r["repeat"]:need((v["raw_tokens"],v["text"])==(seen[r["id"]]["raw_tokens"],seen[r["id"]]["text"]),"repeat deterministic")
  else:seen[r["id"]]=v
 return seen,sha(raw)
def analyze(panel,allrows,sc,cands):
 e=sc.evaluator();report={}
 for d in DIRS:
  rr=[r for r in panel["rows"] if r["direction"]==d];m=e["chrf_pp"]();z={}
  for n,seen in allrows.items():
   v=[seen[r["id"]] for r in rr];st=e["segment_stats"](m,[r["text"] for r in v],[r["reference"] for r in rr])
   flags=[e["failure_flags"](r["source"],r["reference"],x["text"],d.split("-")[1],x["finish"],x["tokens"]) for r,x in zip(rr,v)]
   # Per-sentence chrF++ retained for offline paired analysis (same pinned metric).
   sent={r["id"]:e["score_from_stats"](m,e["segment_stats"](m,[x["text"]],[r["reference"]])) for r,x in zip(rr,v)}
   z[n]=dict(score=e["score_from_stats"](m,st),flags=dict(collections.Counter(f for fs in flags for f in fs)),flag_ids={r["id"]:fs for r,fs in zip(rr,flags) if fs},sentence_scores=sent,output_tokens=sum(len(x["raw_tokens"]) for x in v))
  need("128" in z,"128 baseline present")
  for n in z:
   if n=="128":continue
   for b in ("128","96","64"):
    if b in z and b!=n:z[n]["delta_vs_"+b]=z[n]["score"]-z[b]["score"]
   z[n]["delta"]=z[n]["score"]-z["128"]["score"];z[n]["within_numeric_limit"]=z[n]["delta"]>=-1
   z[n]["new_hard_flag_counts"]={f:max(0,z[n]["flags"].get(f,0)-z["128"]["flags"].get(f,0)) for f in ("empty","truncated","digits_differ_from_reference")}
  report[d]=z
 return dict(status="DEV_NUMERICAL_RESEARCH_ONLY_NOT_QUALITY_ACCEPTANCE",directions=report,limitations="12 exposed dev groups; automatic chrF++ and heuristic flags only. No semantic adjudication, formal quality, G3/G4/G5 or proxy claim.")
def execute(m,binary,dest,rr,counted,plan_sha,runtime_hashes):
 path=P(m["path"]);need(file_sha(path)==m["sha256"],"actual model full digest")
 st=path.stat();need([st.st_dev,st.st_ino,st.st_size]==m["stat"][:3],"model identity changed")
 dest.mkdir(mode=0o700,exist_ok=False)
 with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
 cmd=[x.replace("PORT",str(port)) for x in server_cmd(m,binary)]
 env=dict(HOME="/home/cc",PATH=str(binary.parent)+":/usr/bin:/bin",LANG="C.UTF-8",CUDA_VISIBLE_DEVICES="0",LD_LIBRARY_PATH=str(m.get("ld_library_path") or "/home/cc/.cache/mt-pruning/r20-r1/conda/lib"),NO_PROXY="127.0.0.1,localhost",**{str(k):str(v) for k,v in m.get("env",{}).items()})
 save(dest/"run-plan.json",dict(status="RESOURCE_PREFLIGHT_ONLY",name=m["name"],phase="direct-dev-research",model=m["path"],model_bytes=m["bytes"],expected_model_sha256=m["sha256"],actual_model_sha256=m["sha256"],model_full_hash_rechecked=True,admission_sha256=plan_sha,manifest_sha256=PANEL,sample_ids=[x["id"] for x in rr],requests=78,destination=str(dest),runtime_file_hashes=runtime_hashes,server_command=cmd,server_profile=dict(n_cpu_moe=m["n_cpu_moe"],ctx=m.get("ctx",2048),batch=m.get("batch",512),extra_args=m.get("extra_args",[]),env=m.get("env",{})),blockers=[]))
 log=dest/"server.log";seen={}
 with log.open("xb") as f:
  child=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  try:
   deadline=time.monotonic()+600
   while True:
    need(child.poll() is None,"server exited before ready")
    try:
     with urlopen(f"http://127.0.0.1:{port}/health",timeout=2) as r:
      if r.status==200:break
    except Exception:pass
    need(time.monotonic()<deadline,"server startup deadline");time.sleep(.25)
   with urlopen(f"http://127.0.0.1:{port}/props",timeout=10) as f2:props=json.load(f2)
   need(props.get("model_path")==m["path"],"loaded model path")
   save(dest/"props.json",props)
   with (dest/"runs.jsonl").open("x",encoding="utf-8") as journal:
    for i,x in enumerate(rr):
     need(child.poll() is None,"server exited")
     raw_dir=dest/f"request-{i:03d}";q=counted.body(x["prompt_ids"]);rec=counted.request_once(port,q,log,180,raw_dir);v=rec["verified"]
     need(rec["response"]["model"] in (m["path"],props.get("model_alias")),"response model")
     if x["id"] in seen:need((v["raw_tokens"],v["text"])==seen[x["id"]],"repeat determinism")
     else:seen[x["id"]]=(v["raw_tokens"],v["text"])
     row={"id":x["id"],"direction":x["direction"],"model_sha256":m["sha256"],"repeat":sum(y["id"]==x["id"] for y in rr[:i])>0,"request_directory":raw_dir.name,"text":v["text"],"tokens":v["tokens"],"raw_tokens":v["raw_tokens"],"finish":v["finish"],"timings":v["timings"],"request_sha256":rec["request_sha256"],"response_sha256":rec["response_sha256"],"server_log_sha256":rec["server_log_sha256"],"wall_seconds":rec["wall_seconds"],"task":v["task"],"slot":v["slot"]}
     journal.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n");journal.flush();os.fsync(journal.fileno())
     print(json.dumps({"model":m["name"],"id":row["id"],"finish":row["finish"],"repeat":row["repeat"],"tokens":len(row["raw_tokens"]),"tok_s":round((row["timings"]["predicted_n"] or 0)/(row["timings"]["predicted_ms"] or 1)*1000,2)}),flush=True)
   save(dest/"complete.json",{"status":"NATIVE_GREEDY_RECORDS_COMPLETE_NOT_QUALITY","requests":len(rr),"unique_ids":len(seen),"journal_sha256":file_sha(dest/"runs.jsonl")})
  finally:
   child.terminate()
   try:child.wait(timeout=15)
   except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)
def run(plan_path,plan_sha):
 need(os.geteuid()==1000 and P.home()==P("/home/cc"),"cooperative owner execution identity")
 raw=P(plan_path).read_bytes();need(sha(raw)==plan_sha,"exact plan")
 p=json.loads(raw);need(p["scope"]=="R28_FLEX_PANEL78_RESEARCH" and p["issued_epoch"]<=time.time()<=p["expires_epoch"] and p["driver_sha256"]==sha(P(__file__).read_bytes()),"plan scope")
 need(p["panel_sha256"]==PANEL,"panel pin")
 panel_raw=(SNAP/"panel.json").read_bytes();need(sha(panel_raw)==PANEL,"exact panel");panel=json.loads(panel_raw)
 proto=module("completion");sc=module("score");sc.evaluator();rr=rows(panel,proto);need(len(rr)==78,"exact cap")
 cands=p["models"];need(1<=len(cands)<=4 and len({m["name"] for m in cands})==len(cands),"bounded candidate list")
 os.environ.clear();os.environ.update(HOME="/home/cc",PATH="/usr/bin:/bin",LANG="C.UTF-8",CUDA_VISIBLE_DEVICES="0",NO_PROXY="127.0.0.1,localhost")
 # The shared lease wrapper already holds all three locks for the entire unit.
 lease=json.loads(P("/home/cc/.cache/v100-shared-lease/lease.json").read_bytes())
 need(lease["project"]=="mt-pruning-platform" and lease["batch"]=="r29-depth312" and lease["unit"]=="r29-depth312" and lease["kind"]=="gpu","shared lease identity")
 need("/r29-depth312.service" in P("/proc/self/cgroup").read_text(),"lease unit identity")
 for f,ino in ((P("/home/cc/.cache/v100-shared-lease/lease.lock"),None),(R/"r23-admissions/pipeline.lock",8278004),(R/"r23-admissions/batch.lock",8276097)):
  fd=os.open(f,os.O_RDWR|os.O_NOFOLLOW);st=os.fstat(fd)
  if ino is not None:need((st.st_dev,st.st_ino)==(64512,ino),"original lock identity")
  try:
   fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:pass
  else:raise ValueError("lease lock not held: "+str(f))
  finally:os.close(fd)
 need(p["max_requests"]==312 and len(cands)==4,"bounded depth research")
 gpu=subprocess.run(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=20).stdout.split()
 need(not gpu,"GPU idle")
 need(int(next(x.split()[1] for x in P("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")))*1024>=p.get("min_mem_bytes",30*2**30),"memory")
 need(shutil.disk_usage(R).free>=24*2**30,"disk")
 for m in cands:
  path=P(m["path"]);st=path.stat();need(st.st_size==m["bytes"] and [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]==m["stat"],"model identity "+m["name"])
 binary=P(cands[0]["binary"]);runtime_hashes={k:file_sha(binary.parent/k) for k in module("driver").BINS};BINS=module("driver").BINS
 need(runtime_hashes==p["runtime_hashes"],"exact final flex runtime pins")
 completed={};journal={};metrics={}
 for tag,(root,plan_id,n,status,names) in BASE.items():
  broot=R/root;bc=json.loads((broot/"complete.json").read_bytes());need(bc["status"]==status and bc["requests"]==n,"baseline terminal "+tag)
  old=(broot/"result.json").read_bytes();need(sha(old)==bc["result_sha256"] and json.loads(old)["plan_sha256"]==plan_id,"baseline result "+tag)
  metrics.update(json.loads(old)["metrics"])
  for nm in names:completed[nm],journal[nm]=validate(broot/nm,p["baseline_models"][nm],rr,proto,sc)
 root=P(p["run_root"]);need(root.parent==R and not root.exists(),"single new attempt");root.mkdir(mode=0o700)
 save(root/"admission.json",dict(scope=p["scope"],plan_sha256=plan_sha,plan_path=str(plan_path),controller=p["controller"],reserved_requests=78*len(cands),candidates=[m["name"] for m in cands],runtime_hashes=runtime_hashes,shared_lease=lease))
 try:
  for m in cands:
   dest=root/m["name"];counted=Counted(proto,rr);stop=threading.Event();peak=[0];samples=[0]
   def sample():
    while not stop.is_set():
     try:
      peak[0]=max(peak[0],int(subprocess.check_output(["/usr/bin/nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],timeout=5,text=True).strip()));samples[0]+=1
     except Exception:pass
     stop.wait(1)
   th=threading.Thread(target=sample,daemon=True);th.start()
   try:execute(m,binary,dest,rr,counted,plan_sha,runtime_hashes)
   finally:stop.set();th.join(timeout=6)
   need(counted.sent==78,"exact consumed count")
   completed[m["name"]],journal[m["name"]]=validate(dest,m,rr,proto,sc)
   j=list(map(json.loads,(dest/"runs.jsonl").read_bytes().splitlines()))
   metrics[m["name"]]=dict(requests=len(j),wall_seconds=sum(r["wall_seconds"] for r in j),prompt_tokens=sum(r["timings"]["prompt_n"] for r in j),output_tokens=sum(r["timings"]["predicted_n"] for r in j),prefill_ms=sum(r["timings"]["prompt_ms"] for r in j),decode_ms=sum(r["timings"]["predicted_ms"] for r in j),sampled_gpu_peak_mib=peak[0],gpu_samples=samples[0],decode_ms_per_token=sum(r["timings"]["predicted_ms"] for r in j)/max(1,sum(r["timings"]["predicted_n"] for r in j)),prefill_ms_per_token=sum(r["timings"]["prompt_ms"] for r in j)/max(1,sum(r["timings"]["prompt_n"] for r in j)),server_profile=dict(n_cpu_moe=m["n_cpu_moe"],ctx=m.get("ctx",2048),batch=m.get("batch",512),extra_args=m.get("extra_args",[]),binary=str(m["binary"])))
   print("MODEL_COMPLETE",m["name"],flush=True)
  result=analyze(panel,completed,sc,[m["name"] for m in cands]);result.update(metrics=metrics,journal_sha256=journal,plan_sha256=plan_sha)
  save(root/"result.json",result);save(root/"complete.json",dict(status="R28_FLEX_PANEL78_COMPLETE_NOT_QUALITY_ACCEPTANCE",requests=78*len(cands),candidates=[m["name"] for m in cands],result_sha256=sha((root/"result.json").read_bytes())))
 except BaseException as e:
  save(root/"failed.json",dict(status="STOPPED_PRESERVED_NO_RETRY",completed_models=list(completed),error=type(e).__name__+":"+str(e)));raise
if __name__=="__main__":
 if len(sys.argv)==3 and sys.argv[1]=="--preflight":
  plan_path=P(sys.argv[2]);panel=json.loads((SNAP/"panel.json").read_bytes());proto=module("completion");rr=rows(panel,proto);sc=module("score");sc.evaluator();p=json.loads(plan_path.read_bytes())
  need(p["driver_sha256"]==sha(P(__file__).read_bytes()),"driver pin")
  for m in p["models"]:print(" ".join(server_cmd(m,P(m["binary"]))))
  print("PASS preflight: 78 ordered rows, scorer loaded, %d candidate(s), zero requests"%len(p["models"]))
 elif len(sys.argv)==4 and sys.argv[1]=="--execute":run(sys.argv[2],sys.argv[3])
 else:raise SystemExit("--preflight <plan.json> | --execute <plan.json> <plan_sha>")
