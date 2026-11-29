"""R26 calibration-only native paired panel, pinned R21 transport and scorer."""
import argparse,collections,fcntl,hashlib,importlib.util,json,os,pathlib,subprocess,sys,time
P=pathlib.Path;R=P.home()/".cache/mt-pruning";D=P(__file__).resolve().parent
REPO=P.home()/"mt-pruning-r25-pilot";SRC=REPO/"docs/research";PRE=R/"r25-preflight"
HEAD="5e031226b973017e7f82277d23ab2cd4ae55a3ef"
TREE="ad1d78ca6dc729883a403022b680b5f7c17a3785"
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
NAMES=("128","96","guarded96","r25p2")
PINS={"driver":"5239d0e66e31d188a063ac036f3e3a8d03cd1cbd0d407b83827ae8f4fb0f9c24","completion":"f1e766db6df1335185ea37f531f4d0fc1f22fca8069d0faa60d32a3a6be383b4","score":"6c216472a38ef01526fae45d08fadd93976c31fb84a505fd8d46f1cb301fd954"}
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
def publish(p,x):
 b=canon(x);tmp=p.with_name(p.name+".tmp")
 need(not p.exists(),"existing "+str(p))
 with tmp.open("xb") as f:f.write(b);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p);return sha(b)
def pinned(p,h,git=False):
 b=p.read_bytes();v=hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest() if git else sha(b)
 need(v==h,"pin "+str(p));return b
def module(k):
 p=PRE/f"r21-native-greedy-{k}.py";pinned(p,PINS[k])
 s=importlib.util.spec_from_file_location(k,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def git(*a):return subprocess.check_output(["git","-C",str(REPO),*a],text=True).strip()
def rows():
 need(git("rev-parse",HEAD)==HEAD and git("rev-parse",HEAD+"^{tree}")==TREE,"reviewed source")
 need(git("rev-parse","HEAD")==HEAD and not git("status","--porcelain","--","docs/research"),"clean pinned worktree")
 p=R/"run-d01b-r19/corpus/corpus.jsonl";raw=pinned(p,"9caa788d82dea867889bdac6e62c0f1a3ff1b6d4b3ccd7cad19ba74c5a98a0c4")
 a=json.loads(pinned(SRC/"r23-calibration-pilot-plan.json","3c92bd0a944637ee7eb8d36d271417396b313026",True))
 b=json.loads(pinned(SRC/"r23b-fresh-local-proxy-holdout.json","bc6d92ef87d23c954cd1c3f86527a39b52b5cc18",True))
 c=json.loads(pinned(SRC/"r23f-expanded-calibration-plan.json","a1047d1a7c5624ed0e3a868bd5d76eef4c754915",True))
 ex={z["line"] for z in a["plan"]["holdout"]+b["rows"]+c["holdout"]}|{103,104,142}
 fit={z["line"] for z in a["plan"]["fit"]+c["fit"]}
 pool=[]
 for line in raw.splitlines():
  r=json.loads(line)
  if r["split"]!="calibration" or r["line"] in ex:continue
  need(r["direction"] in DIRS and r["id"].startswith("calibration:"),"scope")
  pool.append({k:r[k] for k in ("id","direction","line","flores_split","source","reference","tgt_lang","prompt_ids")})
 need(len({r["id"] for r in pool})==len(pool),"duplicate ID")
 # All eligible rows, not cherry-picked. Source group is preserved across directions.
 pool.sort(key=lambda r:(DIRS.index(r["direction"]),sha(("r26-panel-v1:"+r["id"]).encode())))
 need(all(sum(r["direction"]==d for r in pool)>=1 for d in DIRS),"direction coverage")
 return pool,ex,fit
def models(driver):
 m={}
 for n in NAMES[:3]:
  p,z,h=driver.model_identity(n);m[n]=dict(path=str(p),bytes=z,sha256=h)
 p=R/"r25-exploratory/r25p2-f16/model.gguf";n=45953803936;h="62ef14434a1c7f73d0dba0b278e9d9993cc76b9b8cefc7f5c7a07f5c21bc6762"
 need(p.is_file() and p.stat().st_size==n,"r25p2 size")
 m["r25p2"]=dict(path=str(p),bytes=n,sha256=h)
 need(m["guarded96"]["sha256"]=="4b9df0b0382e22c7cc613fd06b50911b3aae22996073184affcbf4128516f41f","guarded identity")
 return m
def freeze():
 driver=module("driver");proto=module("completion")
 a,ex,fit=rows()
 for r in a:proto.body(r["prompt_ids"])
 counts=dict(collections.Counter(r["direction"] for r in a))
 repeats=[next(r["id"] for r in a if r["direction"]==d) for d in DIRS]
 plan=dict(status="R26_CALIBRATION_ONLY_FROZEN_EXPLORATORY",source_head=HEAD,source_tree=TREE,corpus_sha256=driver.CORPUS_SHA,source_pins=PINS,exclusions=dict(aligned_lines=sorted(ex),holdout_fresh="FORBIDDEN",validation_test="FORBIDDEN"),counts=counts,unique_source_lines=len({r["line"] for r in a}),prior_fit_overlap=dict(collections.Counter(r["direction"] for r in a if r["line"] in fit)),rows=a,repeat_ids=repeats,models=models(driver),binary_hashes=driver.BINS,limits=dict(sampling="R21 exact greedy native",panel="all eligible calibration rows, below target quota, exploratory, correlated source lines",new_flag_types=["empty","truncated","digits_differ_from_reference","degenerate_repetition","wrong_script","untranslated_copy"],ranking="additional output flags first, worst directional delta second, zh-my and my-zh third; descriptive only"))
 h=publish(D/"panel.json",plan);print(json.dumps(dict(status=plan["status"],sha256=h,counts=counts,unique_source_lines=plan["unique_source_lines"],fit_overlap=plan["prior_fit_overlap"],requests=4*(len(a)+6))),flush=True)
def panel(h):
 p=json.loads(pinned(D/"panel.json",h));a,ex,fit=rows();need(p["rows"]==a and p["exclusions"]["aligned_lines"]==sorted(ex),"frozen panel")
 return p
def execute(h):
 driver=module("driver");proto=module("completion");sc=module("score");p=panel(h);need(p["models"]==models(driver),"model pin")
 for k,v in driver.BINS.items():need(driver.file_sha(driver.R20/"build/bin"/k)==v,"binary "+k)
 # Reuse verified driver per model; no restart from partial journal without a distinct audited resume.
 for n in NAMES:
  dst=D/n;expected=p["models"][n]
  if dst.exists():
   need((dst/"complete.json").is_file(),"incomplete model attempt: preserve and inspect "+n)
   verify(n,p,proto,sc);print("REUSE_VERIFIED_COMPLETE",n,flush=True);continue
  want=p["rows"]+[next(x for x in p["rows"] if x["id"]==i) for i in p["repeat_ids"]]
  pl=dict(status="RESOURCE_PREFLIGHT_ONLY",name=n,phase="r26-calibration",model=expected["path"],model_bytes=expected["bytes"],expected_model_sha256=expected["sha256"],manifest_sha256=h,sample_ids=[x["id"] for x in want],requests=len(want),destination=str(dst),runtime_file_hashes=driver.BINS,blockers=[])
  a=dict(status="R26_EXCLUSIVE_CALIBRATION_ADMISSION",panel_sha256=h,model=expected,source_head=HEAD,holdout_fresh="FORBIDDEN",requests=len(want))
  ah=publish(D/f"{n}-admission.json",a)
  print(json.dumps(dict(status="MODEL_START",name=n,requests=len(want))),flush=True)
  driver.execute(pl,want,proto,ah)
  verify(n,p,proto,sc)
  print(json.dumps(dict(status="MODEL_COMPLETE",name=n,requests=len(want))),flush=True)
def verify(n,p,proto,sc):
 root=D/n;expected=p["models"][n];plan=json.loads((root/"run-plan.json").read_bytes());complete=json.loads((root/"complete.json").read_bytes())
 raw=(root/"runs.jsonl").read_bytes();want=p["rows"]+[next(x for x in p["rows"] if x["id"]==i) for i in p["repeat_ids"]]
 need(plan["actual_model_sha256"]==expected["sha256"] and plan["model"]==expected["path"] and plan["sample_ids"]==[x["id"] for x in want] and complete["journal_sha256"]==sha(raw),"run binding")
 props=json.loads((root/"props.json").read_bytes());need(props["model_path"]==expected["path"],"props")
 rr=list(map(json.loads,raw.splitlines()));need(len(rr)==len(want)==complete["requests"],"request coverage")
 seen={}
 for i,(r,x) in enumerate(zip(rr,want)):
  z=sc.verify_row(proto,root,r,x,i,expected["sha256"],(expected["path"],props.get("model_alias")))
  need(r["repeat"]==(r["id"] in seen),"repeat marker")
  if r["repeat"]:need(z["tokens"]==seen[r["id"]]["tokens"] and z["text"]==seen[r["id"]]["text"],"determinism")
  else:seen[r["id"]]=z
 return seen
def score(h):
 p=panel(h);proto=module("completion");sc=module("score");e=sc.evaluator()
 out={n:verify(n,p,proto,sc) for n in NAMES};report={}
 for d in DIRS:
  xs=[r for r in p["rows"] if r["direction"]==d];refs=[r["reference"] for r in xs];m=e["chrf_pp"]();g={};stats={}
  for n in NAMES:
   zs=[out[n][r["id"]] for r in xs]
   stats[n]=e["segment_stats"](m,[z["text"] for z in zs],refs)
   fs=[e["failure_flags"](r["source"],r["reference"],z["text"],r["tgt_lang"],z["finish"],z["tokens"]) for r,z in zip(xs,zs)]
   g[n]=dict(score=e["score_from_stats"](m,stats[n]),flags=dict(collections.Counter(f for a in fs for f in a)),flag_ids={r["id"]:f for r,f in zip(xs,fs) if f})
  for n in NAMES[1:]:
   g[n]["delta"]=g[n]["score"]-g["128"]["score"]
   # Within each direction one row per aligned source line; bootstrap is directional only.
   need(len({r["line"] for r in xs})==len(xs),"direction line uniqueness")
   g[n]["paired_bootstrap_exploratory"]=e["paired_bootstrap"](m,stats["128"],stats[n])
  report[d]=dict(n=len(xs),models=g)
 x=dict(status="R26_CALIBRATION_NATIVE_COMPARISON_NOT_QUALITY_ACCEPTANCE",panel_sha256=h,directions=report,limits="Small calibration panel; prior Fit overlap, no independent validation/test, no proxy qualification, no formal pass.")
 print(json.dumps(dict(report_sha256=publish(D/"report.json",x),**x),ensure_ascii=False),flush=True)
if __name__=="__main__":
 q=argparse.ArgumentParser();q.add_argument("mode",choices=("freeze","execute","score"));q.add_argument("--panel-sha");a=q.parse_args()
 if a.mode=="freeze":freeze()
 else:
  need(a.panel_sha is not None,"panel pin")
  if a.mode=="execute":
   with (R/"r23-admissions/pipeline.lock").open("a+") as l,(R/"r23-admissions/batch.lock").open("a+") as b:
    fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(a.panel_sha)
  else:score(a.panel_sha)
