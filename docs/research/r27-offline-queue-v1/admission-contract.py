"""Offline admission contract validator. No actual model dispatch or trusted receipt issuance."""
import hashlib,json,pathlib,re,os,sys,tempfile,copy
P=pathlib.Path
HEX=re.compile(r"[0-9a-f]{64}\Z")
SOURCE="c0f31f9243f2be7c67971b3195606bbb5ed4fa9ceb035add2520480b67f38e5b"
COMPACT="baf285001817a5e3b623c4d4e20844f1dbe23e14d79bf930ffc0c8b9aea3d9bd"
MASK="23d615b5f6e33af73c008729a34b3a0dbe9713508a5fd299b72ee9559180e8e7"
def need(x,m):
 if not x:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def load(p,expected):
 need(bool(HEX.fullmatch(expected)) and p==p.resolve() and p.is_file() and not p.is_symlink(),"canonical pinned input")
 b=p.read_bytes();need(sha(b)==expected,"trusted digest");return json.loads(b)
def _validate_fields(trust,task,review,queue_bytes,inputs):
 """trust MUST come from an independent authenticated task authority, never caller plan.
 This pure verifier does not establish provenance/authenticity of the trust argument."""
 need(trust["status"]=="INDEPENDENT_AUTHORITY_PIN_SET" and all(HEX.fullmatch(trust[k]) for k in ("task_sha256","review_sha256","queue_sha256")),"trusted anchor")
 need(sha(canon(task))==trust["task_sha256"] and sha(canon(review))==trust["review_sha256"] and sha(queue_bytes)==trust["queue_sha256"],"anchor mismatch")
 need(review["verdict"]=="ACCEPT_SCOPED_REAL_MECHANISM_ONLY" and review["task_sha256"]==trust["task_sha256"] and review["queue_sha256"]==trust["queue_sha256"] and review["independent"] is True,"review scope")
 need(task["queue_sha256"]==trust["queue_sha256"] and task["role"]=="CONTROLLER_REAL_MECHANISM" and task["owner_availability_confirmed"] is True,"task scope")
 need(task["models"]=={"full128":SOURCE,"compact96":COMPACT} and task["mask_sha256"]==MASK,"model identity")
 q=json.loads(queue_bytes);need(q["status"]=="PROPOSED_SUCCESSOR_NOT_ADMITTED" and q["trajectories"]==48 and q["maximum_attempts"]==1,"queue scope")
 need(task["minimum_mem_available"]==50*2**30 and task["required_free_before_all_builds"]==q["required_free_before_all_builds"],"resource floor")
 root=P(task["root"]);need(str(root)=="/home/cc/.cache/mt-pruning","canonical root")
 need(task["locks"]==[str(root/"r23-admissions"/n) for n in ("pipeline.lock","batch.lock")],"lock namespace")
 need(task["environment"]=={"CUDA_VISIBLE_DEVICES":"","GGML_CUDA_DISABLE_FUSION":"1","LANG":"C","PATH":"/usr/bin:/bin","LD_LIBRARY_PATH":str(root/"r20-r1/conda/lib")+":"+str(root/"r20-r1/build/bin")},"environment")
 need(task["runtime_inventory_sha256"]==trust["runtime_inventory_sha256"] and HEX.fullmatch(task["runtime_inventory_sha256"]),"inventory pin")
 expected={r["row"]["direction"]:r["row"] for r in q["runs"] if r["path"]=="full128" and r["observer"]}
 need(set(inputs)==set(expected),"input coverage")
 for d,row in expected.items():
  v=inputs[d];need(v["id"]==row["id"] and v["id"].startswith("calibration:"),"row identity")
  for k in ("prompt","forced"):
   ids=v[k];need(len(ids)==row[k+"_tokens"] and all(type(t)==int and 0<=t<200000 for t in ids),"token shape")
   need(sha(canon(ids))==row[k+"_sha256"],"token digest")
 need(task["max_attempts"]==1 and task["max_trajectories"]==48,"global budget")
 return dict(status="CONTRACT_FIELDS_VERIFIED_NOT_LIVE_ADMISSION",task_sha256=trust["task_sha256"],review_sha256=trust["review_sha256"],queue_sha256=trust["queue_sha256"])
def validate(trust,task,review,queue_bytes,inputs):
 need(sha(queue_bytes)=="4b927480d538d2185082ce7205f08772bb949a1ffca20618cc36e52ff75e7fc9","exact successor queue")
 q=json.loads(queue_bytes)
 dirs={"zh-my","my-zh","zh-en","en-zh","en-my","my-en"}
 paths={"full128","noop128","masked128","compact96"}
 expected={f"{p}/{d}/{m}" for p in paths for d in dirs for m in ("off","on")}
 need(len(q["runs"])==48 and {r["run_id"] for r in q["runs"]}==expected and set(inputs)==dirs,"complete matrix")
 need(sum(len(r["steps"]) for r in q["runs"])==512 and sum(s["tokens"] for r in q["runs"] for s in r["steps"])==7080,"coverage")
 return _validate_fields(trust,task,review,queue_bytes,inputs)
def selftest():
 # Pure synthetic fixture. Never issues a real trust receipt.
 p=[1,2];f=list(range(8));row=dict(id="calibration:zh-my:1",direction="zh-my",prompt_tokens=2,prompt_sha256=sha(canon(p)),forced_tokens=8,forced_sha256=sha(canon(f)))
 q=canon(dict(status="PROPOSED_SUCCESSOR_NOT_ADMITTED",trajectories=48,maximum_attempts=1,required_free_before_all_builds=155632947520,runs=[dict(path="full128",observer=True,row=row)]))
 root="/home/cc/.cache/mt-pruning";env={"CUDA_VISIBLE_DEVICES":"","GGML_CUDA_DISABLE_FUSION":"1","LANG":"C","PATH":"/usr/bin:/bin","LD_LIBRARY_PATH":root+"/r20-r1/conda/lib:"+root+"/r20-r1/build/bin"}
 t=dict(queue_sha256=sha(q),role="CONTROLLER_REAL_MECHANISM",owner_availability_confirmed=True,models={"full128":SOURCE,"compact96":COMPACT},mask_sha256=MASK,minimum_mem_available=50*2**30,required_free_before_all_builds=155632947520,root=root,locks=[root+"/r23-admissions/"+n for n in ("pipeline.lock","batch.lock")],environment=env,runtime_inventory_sha256="a"*64,max_attempts=1,max_trajectories=48)
 r=dict(verdict="ACCEPT_SCOPED_REAL_MECHANISM_ONLY",task_sha256=sha(canon(t)),queue_sha256=sha(q),independent=True)
 a=dict(status="INDEPENDENT_AUTHORITY_PIN_SET",task_sha256=sha(canon(t)),review_sha256=sha(canon(r)),queue_sha256=sha(q),runtime_inventory_sha256="a"*64)
 i={"zh-my":dict(id=row["id"],prompt=p,forced=f)}
 assert _validate_fields(a,t,r,q,i)["status"].startswith("CONTRACT_FIELDS")
 bad=[(a,dict(t,owner_availability_confirmed=False),r,q,i),(a,t,dict(r,verdict="REMEDIATE"),q,i),(a,t,r,q+b" ",i),(a,t,r,q,{"zh-my":dict(i["zh-my"],prompt=[1,3])}),(dict(a,review_sha256="0"*64),t,r,q,i)]
 # Exercise semantic checks even when a synthetic authority recomputes its pins.
 for field,value in (("root","/tmp/alternate"),("minimum_mem_available",0),("environment",dict(env,LD_PRELOAD="/tmp/x")),("max_attempts",2)):
  tt=dict(t,**{field:value});rr=dict(r,task_sha256=sha(canon(tt)));aa=dict(a,task_sha256=sha(canon(tt)),review_sha256=sha(canon(rr)));bad.append((aa,tt,rr,q,i))
 for args in bad:
  try:_validate_fields(*args)
  except ValueError:pass
  else:raise AssertionError("bad admission accepted")
 try:validate(a,t,r,q,i)
 except ValueError:pass
 else:raise AssertionError("synthetic queue accepted in production validator")
 print("PASS synthetic admission bindings and 10 negatives; trusted provenance/live resource/lock/launcher NOT_RUN")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
