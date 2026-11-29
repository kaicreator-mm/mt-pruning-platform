"""One reviewed diagnostic control wave. No candidate launch, no protected access.
Requires frozen externally reviewed task/receipt digests. Not run in preparation.
"""
import argparse,fcntl,hashlib,importlib.util,json,os,pathlib,signal,subprocess,sys
import admission as gate
P=pathlib.Path
PINS={"driver":"5239d0e66e31d188a063ac036f3e3a8d03cd1cbd0d407b83827ae8f4fb0f9c24","protocol":"f1e766db6df1335185ea37f531f4d0fc1f22fca8069d0faa60d32a3a6be383b4"}
MODELS={"128":("c0f31f9243f2be7c67971b3195606bbb5ed4fa9ceb035add2520480b67f38e5b",60159655456),"96":("baf285001817a5e3b623c4d4e20844f1dbe23e14d79bf930ffc0c8b9aea3d9bd",45953803808)}
def contract_hash(plan):
 data={k:v for k,v in plan.items() if k not in ("execution_contract_sha256","review_receipt_sha256")}
 return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def validate_contract(plan,receipt,review_sha):
 need(plan["status"]=="R27_INDEPENDENTLY_REVIEWED_DIAGNOSTIC_CONTROL_ADMISSION","review admission")
 need(plan["review_receipt_sha256"]==review_sha and len(review_sha)==64,"review pin")
 need(plan["execution_contract_sha256"]==contract_hash(plan),"execution contract")
 need(receipt["result"]=="ACCEPT_SCOPED_DIAGNOSTIC_CONTROL_ONLY" and receipt["panel_sha256"]==plan["panel_sha256"] and receipt["execution_contract_sha256"]==plan["execution_contract_sha256"],"review scope")
 need(plan["name"] in MODELS and plan["phase"]=="r27-main-calibration","control only")
 need((plan["expected_model_sha256"],plan["model_bytes"])==MODELS[plan["name"]],"known control identity")
 need(plan["driver_sha256"]==PINS["driver"] and plan["protocol_sha256"]==PINS["protocol"],"pinned transport")
def need(x,m):gate.need(x,m)
def load(n,p,h):
 need(gate.sha_file(p)==h,"module pin "+n)
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def read(p,h):
 need(gate.sha_file(p)==h,"json pin");return json.loads(p.read_bytes())
def execute(args):
 plan=read(args.plan,args.plan_sha)
 receipt=read(args.receipt,args.review_sha)
 validate_contract(plan,receipt,args.review_sha)
 need(P(plan["model"]).is_file() and P(plan["model"]).stat().st_size==plan["model_bytes"],"model bytes")
 need(plan["destination"]==str(P(plan["destination"]).resolve()) and not P(plan["destination"]).exists(),"new run")
 panel=read(args.panel,plan["panel_sha256"]);rows=panel["rows"];dirs=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
 need(len(rows)==192 and len({r["id"] for r in rows})==192 and len({r["line"] for r in rows})==32,"panel count")
 need(all(r["split"]=="calibration" and r["flores_split"]=="dev" for r in rows),"no protected rows")
 groups={r["line"] for r in rows};need(all({r["line"] for r in rows if r["direction"]==d}==groups for d in dirs),"aligned groups")
 want=rows+[next(r for r in rows if r["direction"]==d) for d in dirs]
 need(plan["sample_ids"]==[r["id"] for r in want] and plan["requests"]==198,"exact wave")
 root=P(plan["root"]);need(root==root.resolve(),"root")
 driver=load("r21driver",P(plan["driver_path"]),plan["driver_sha256"]);proto=load("r21protocol",P(plan["protocol_path"]),plan["protocol_sha256"])
 # A reviewed runtime manifest must enumerate every required binary, library,
 # tokenizer and relevant environment file. Verify exact bytes, not just version names.
 files=plan["runtime_files"];need(isinstance(files,dict) and len(files)>3,"runtime inventory")
 for path,h in files.items():need(P(path).is_file() and gate.sha_file(path)==h,"runtime pin "+path)
 need(all(str(driver.R20/"build/bin"/k) in files and files[str(driver.R20/"build/bin"/k)]==v for k,v in driver.BINS.items()),"driver binaries")
 for r in want:proto.body(r["prompt_ids"])
 def guarded_resources():
  x=original_resources();mem=int(next(l.split()[1] for l in P("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))*1024
  b=gate.blockers(dict(mem_available=mem,gpu_pids=x["gpu_pids"],model_processes=x["model_processes"],free_bytes=x["free_bytes"]))
  return {**x,"blockers":sorted(set(x["blockers"]+b))}
 original_resources=driver.resources
 # Module-local subprocess proxy: preserve run(), only gate server Popen.
 class Proxy:
  def __getattr__(self,n):return getattr(subprocess,n)
  def Popen(self,cmd,*a,**kw):
   need(cmd[0]==str(driver.R20/"build/bin/llama-server"),"unexpected spawn")
   need(not guarded_resources()["blockers"],"immediate pre-spawn resource gate")
   return subprocess.Popen(cmd,*a,**kw)
 with (root/"r23-admissions/pipeline.lock").open("a+") as a,(root/"r23-admissions/batch.lock").open("a+") as b:
  fcntl.flock(a,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB)
  need(not guarded_resources()["blockers"],"pre-hash resources")
  driver.resources=guarded_resources;driver.subprocess=Proxy()
  # Driver rehashes model and checks resources after hash. SIGALRM/SIGTERM raise
  # into the driver's owned-server finally; external hard kill remains non-resumable.
  def stop(signum,frame):raise TimeoutError("bounded wave interrupted")
  signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop);signal.alarm(14400)
  try:driver.execute(plan,want,proto,args.plan_sha)
  finally:signal.alarm(0)
 print("CONTROL_RECORDS_COMPLETE_NOT_QUALITY")
if __name__=="__main__":
 q=argparse.ArgumentParser()
 for n in ("plan","receipt","panel"):q.add_argument("--"+n,type=P,required=True)
 for n in ("plan-sha","review-sha"):q.add_argument("--"+n,required=True)
 execute(q.parse_args())
