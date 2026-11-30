"""Direct physical dev-only paired research. No masked proxy or G4 qualification.
Reuse exact existing native driver and greedy protocol. One fixed 156-request tranche.
"""
import hashlib,importlib.util,json,os,pathlib,sys,fcntl,subprocess,shutil,time,re,threading,collections
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning");HERE=P(__file__).resolve().parent
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
SCOPE="R27_DIRECT_PHYSICAL_DEV156_RESEARCH"
PINS={"driver":"5239d0e66e31d188a063ac036f3e3a8d03cd1cbd0d407b83827ae8f4fb0f9c24","completion":"f1e766db6df1335185ea37f531f4d0fc1f22fca8069d0faa60d32a3a6be383b4","score":"6c216472a38ef01526fae45d08fadd93976c31fb84a505fd8d46f1cb301fd954"}
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def save(p,x):
 with p.open("xb") as f:f.write(canon(x));f.flush();os.fsync(f.fileno())
def module(k):
 p=HERE/("r21-native-greedy-"+k+".py");need(sha(p.read_bytes())==PINS[k],"pinned "+k)
 s=importlib.util.spec_from_file_location(k,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def rows(panel,proto):
 g=panel["groups"];rr=panel["rows"]
 need(len(g)==len(set(g))==12 and len(rr)==len({r["id"] for r in rr})==72 and {(r["group"],r["direction"]) for r in rr}=={(x,d) for x in g for d in DIRS},"exact paired dev matrix")
 need(all(r["flores_split"]=="dev" and r["split"]=="calibration" for r in rr),"dev only")
 for r in rr:proto.body(r["prompt_ids"])
 return rr+[next(r for r in rr if r["direction"]==d) for d in DIRS]
class Counted:
 def __init__(self,p,rr):self.p=p;self.rr=rr;self.sent=0
 def body(self,ids):return self.p.body(ids)
 def request_once(self,port,q,log,timeout,capture_dir):
  need(self.sent<len(self.rr) and q==self.p.body(self.rr[self.sent]["prompt_ids"]) and capture_dir.name==f"request-{self.sent:03d}","exact request order/count")
  self.sent+=1
  return self.p.request_once(port,q,log,timeout,capture_dir)
def validate(root,model,rr,p,sc):
 raw=(root/"runs.jsonl").read_bytes();j=list(map(json.loads,raw.splitlines()));c=json.loads((root/"complete.json").read_bytes());rp=json.loads((root/"run-plan.json").read_bytes());props=json.loads((root/"props.json").read_bytes())
 need(len(j)==len(rr)==c["requests"]==78 and c["unique_ids"]==72 and c["journal_sha256"]==sha(raw) and rp["actual_model_sha256"]==model["sha256"] and rp["model_full_hash_rechecked"] is True and props["model_path"]==model["path"],"native run receipt")
 seen={}
 for i,(r,x) in enumerate(zip(j,rr)):
  v=sc.verify_row(p,root,r,x,i,model["sha256"],(model["path"],props.get("model_alias")))
  need(r["repeat"]==(r["id"] in seen),"repeat marker")
  if r["repeat"]:need((v["raw_tokens"],v["text"])==(seen[r["id"]]["raw_tokens"],seen[r["id"]]["text"]),"repeat deterministic")
  else:seen[r["id"]]=v
 return seen,sha(raw)
def analyze(panel,allrows,sc):
 e=sc.evaluator();report={}
 for d in DIRS:
  rr=[r for r in panel["rows"] if r["direction"]==d];m=e["chrf_pp"]();z={}
  for n,seen in allrows.items():
   v=[seen[r["id"]] for r in rr];st=e["segment_stats"](m,[r["text"] for r in v],[r["reference"] for r in rr])
   flags=[e["failure_flags"](r["source"],r["reference"],x["text"],d.split("-")[1],x["finish"],x["tokens"]) for r,x in zip(rr,v)]
   z[n]=dict(score=e["score_from_stats"](m,st),flags=dict(collections.Counter(f for fs in flags for f in fs)),flag_ids={r["id"]:fs for r,fs in zip(rr,flags) if fs})
  z["96"]["delta"]=z["96"]["score"]-z["128"]["score"]
  z["96"]["within_numeric_limit"]=z["96"]["delta"]>=-1
  z["96"]["new_hard_flag_counts"]={f:max(0,z["96"]["flags"].get(f,0)-z["128"]["flags"].get(f,0)) for f in ("empty","truncated","digits_differ_from_reference")}
  report[d]=z
 return dict(status="DEV_NUMERICAL_RESEARCH_ONLY_NOT_QUALITY_ACCEPTANCE",directions=report,limitations="12 exposed dev groups; no semantic adjudication, formal quality, G3/G4/G5 or proxy claim.")
def review(plan_sha,comment):
 c=json.loads(subprocess.check_output(["/usr/bin/gh","api","repos/kaicreator-mm/mt-pruning-platform/issues/comments/"+str(comment)],timeout=40))
 need(c["id"]==comment and c["user"]["login"]=="kaicreator-mm","review identity")
 b=re.findall(r"```json\n(.*?)\n```",c["body"],re.S);need(len(b)==1,"review receipt")
 r=json.loads(b[0]);need(r["kind"]=="DIRECT_RESEARCH_REVIEW" and r["scope"]==SCOPE and r["plan_sha256"]==plan_sha and r["independent"] is True and r["revoked"] is False and r["verdict"]=="ACCEPT_SCOPED_DEV156_PHYSICAL_RESEARCH" and r["max_requests"]==156,"exact research admission")
 return dict(comment=comment,body_sha256=sha(c["body"].encode()),review_sha256=sha(canon(r)),updated_at=c["updated_at"])
def run(plan_sha,comment):
 need(os.geteuid()==1000 and P.home()==P("/home/cc"),"cooperative owner execution identity")
 raw=(HERE/"plan.json").read_bytes();need(sha(raw)==plan_sha,"exact plan")
 p=json.loads(raw);need(p["scope"]==SCOPE and p["max_requests"]==156 and p["issued_epoch"]<=time.time()<=p["expires_epoch"] and p["driver_sha256"]==sha(P(__file__).read_bytes()),"plan scope")
 rev=review(plan_sha,comment)
 panel_raw=(HERE/"panel.json").read_bytes();need(sha(panel_raw)==p["panel_sha256"],"exact panel")
 panel=json.loads(panel_raw);d=module("driver");proto=module("completion");sc=module("score")
 rr=rows(panel,proto);need(len(rr)==78,"exact cap")
 sc.evaluator()
 os.environ.clear();os.environ.update(HOME="/home/cc",PATH="/usr/bin:/bin",LANG="C.UTF-8",CUDA_VISIBLE_DEVICES="0",NO_PROXY="127.0.0.1,localhost")
 locks=[]
 for name,ino in (("pipeline.lock",8278004),("batch.lock",8276097)):
  fd=os.open(R/"r23-admissions"/name,os.O_RDWR|os.O_NOFOLLOW);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);st=os.fstat(fd);need((st.st_dev,st.st_ino)==(64512,ino),"original lock");locks.append(fd)
 need(not d.resources()["blockers"] and shutil.disk_usage(R).free>=24*2**30,"idle and disk")
 need(int(next(x.split()[1] for x in P("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")))*1024>=50*2**30,"memory")
 for n,h in d.BINS.items():need(d.file_sha(d.R20/"build/bin"/n)==h,"native binary pin")
 for n,m in p["models"].items():
  path,size,digest=d.model_identity(n);need(str(path)==m["path"] and size==m["bytes"] and digest==m["sha256"],"model identity")
  st=path.stat();need([st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]==m["stat"],"model identity changed")
 root=P(p["run_root"]);need(root.parent==R and not root.exists(),"single attempt root");root.mkdir(mode=0o700)
 save(root/"admission.json",dict(scope=SCOPE,plan_sha256=plan_sha,review=rev,reserved_requests=156))
 completed={};metrics={};journal={}
 try:
  for n in ("128","96"):
   m=p["models"][n];dest=root/n
   pl=dict(status="RESOURCE_PREFLIGHT_ONLY",name=n,phase="direct-dev-research",model=m["path"],model_bytes=m["bytes"],expected_model_sha256=m["sha256"],manifest_sha256=p["panel_sha256"],sample_ids=[x["id"] for x in rr],requests=78,destination=str(dest),runtime_file_hashes=d.BINS,blockers=[])
   counted=Counted(proto,rr);stop=threading.Event();peak=[0];samples=[0]
   def sample():
    while not stop.is_set():
     try:
      peak[0]=max(peak[0],int(subprocess.check_output(["/usr/bin/nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],timeout=5,text=True).strip()));samples[0]+=1
     except Exception:pass
     stop.wait(3)
   th=threading.Thread(target=sample,daemon=True);th.start()
   try:d.execute(pl,rr,counted,plan_sha)
   finally:stop.set();th.join(timeout=6)
   need(counted.sent==78,"exact consumed count")
   completed[n],journal[n]=validate(dest,m,rr,proto,sc)
   j=list(map(json.loads,(dest/"runs.jsonl").read_bytes().splitlines()))
   metrics[n]=dict(requests=len(j),wall_seconds=sum(r["wall_seconds"] for r in j),prompt_tokens=sum(r["timings"]["prompt_n"] for r in j),output_tokens=sum(r["timings"]["predicted_n"] for r in j),prefill_ms=sum(r["timings"]["prompt_ms"] for r in j),decode_ms=sum(r["timings"]["predicted_ms"] for r in j),sampled_gpu_peak_mib=peak[0],gpu_samples=samples[0])
   print("MODEL_COMPLETE",n,flush=True)
  result=analyze(panel,completed,sc);result.update(metrics=metrics,journal_sha256=journal,plan_sha256=plan_sha)
  save(root/"result.json",result);save(root/"complete.json",dict(status="DIRECT_PHYSICAL_DEV156_COMPLETE_NOT_QUALITY_ACCEPTANCE",requests=156,result_sha256=sha((root/"result.json").read_bytes())))
 except BaseException as e:
  save(root/"failed.json",dict(status="STOPPED_PRESERVED_NO_RETRY",completed_models=list(completed),error=type(e).__name__+":"+str(e)));raise
if __name__=="__main__":
 if sys.argv[1:]==["--preflight"]:
  d=module("driver");p=module("completion");sc=module("score");rr=rows(json.loads((HERE/"panel.json").read_bytes()),p);sc.evaluator()
  assert len(rr)==78 and Counted(p,rr).sent==0
  print("PASS actual pinned native driver/protocol/scorer imports, 72 dev rows +6 repeats, zero requests")
 elif len(sys.argv)==4 and sys.argv[1]=="--execute":run(sys.argv[2],int(sys.argv[3]))
 else:raise SystemExit("preflight or independently admitted exact execution only")
