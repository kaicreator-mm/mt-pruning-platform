"""Fixed external-authority entry preparation. Never creates authority anchors.
No real CLI; actual authority account/ACL and live native runtime remain separate gates."""
import pathlib,sys,json,hashlib,importlib.util,subprocess,time,os,stat,contextlib,signal
P=pathlib.Path
def mod(n,f):
 s=importlib.util.spec_from_file_location(n,P(__file__).with_name(f));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
e=a=h=w=None
ROOT=P("/home/cc/.cache/mt-pruning")
ANCHOR=P("/etc/mt-pruning/r27-authority/anchor-label-successor.json")
REGISTRY=P("/var/lib/mt-pruning-authority/r27-mechanism.sqlite")
LOCKS=[ROOT/"r23-admissions/pipeline.lock",ROOT/"r23-admissions/batch.lock"]
REQUIRED={"canonical-entry.py","fixed-entry-preparation.py","authority-loader.py","admission-contract.py","real-wave-hooks.py","runtime-gates.py","masked-builder.py","stream-patch.py","compact-byte-verification.py","input-binding.py","trajectory.py","observed-validation.py","noop-comparator.py","wave-orchestrator.py","owned-stage.py","supervised-wave.py","bound-trace.py","native-evidence.py","trace-runner-v3.cpp","observer-evidence-v3.hpp","successor-queue.json","queue.json","bias-plan.json","package-manifest.json"}
def need(v,m):
 if not v:raise ValueError(m)
def load_anchor():
 # Provisioning is deliberately not implemented: independent authority must
 # own and authenticate this store outside optimizer's write access.
 need(ANCHOR==ANCHOR.resolve() and ANCHOR.is_file() and not ANCHOR.is_symlink(),"canonical anchor")
 st=ANCHOR.stat();need(st.st_uid!=os.geteuid() and stat.S_IMODE(st.st_mode)&0o022==0,"external authority owner/mode")
 x=json.loads(ANCHOR.read_bytes());need(x["registry"]==str(REGISTRY) and x["root"]==str(ROOT) and x["locks"]==list(map(str,LOCKS)) and set(x["required_code"])==REQUIRED,"fixed scope")
 return x
def bootstrap(code_root,anchor):
 global e,a,h,w
 need(code_root==P(__file__).resolve().parent and code_root==code_root.resolve(),"actual executing code root")
 pins=anchor["code_manifest"];need(set(pins)==REQUIRED and set(anchor["required_code"])==REQUIRED,"complete package")
 for name,digest in pins.items():
  p=code_root/name;need(p.is_file() and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==digest,"package pin "+name)
 manifest=json.loads((code_root/"package-manifest.json").read_bytes())
 need(manifest["files"]=={n:pins[n] for n in REQUIRED-{"package-manifest.json"}} and manifest["bias_source"]=="docs/research/r27-native-mechanism-prep-v1/bias-plan.json" and pins["bias-plan.json"]=="61e532de6d5d223bac86a6066548b865afea2a1afc1ff58a04808dc46ec1aa5f","deterministic package manifest")
 # All executable modules verified before import. Deployment must also make
 # this package immutable to the runner UID.
 e=mod("entry","canonical-entry.py");a=mod("authority","authority-loader.py");h=mod("hooks","real-wave-hooks.py");w=mod("wave","wave-orchestrator.py")
def fetch_refs(anchor,transport):
 out={};records={}
 for role,marker in (("task","TASK"),("review","REVIEW")):
  q=anchor["github"][role];raw=transport(f"issues/comments/{q['comment_id']}")
  value,ref=a.extract(raw,q["issue"],q["comment_id"],q["login"],marker)
  records[role]=value;out[role]=ref
 need(out==anchor["refs"],"edited/replaced receipt")
 commit=transport("git/commits/"+anchor["head"]);pr=transport("pulls/5")
 need(commit["sha"]==anchor["head"] and commit["tree"]["sha"]==anchor["tree"] and pr["head"]["sha"]==anchor["head"] and pr["state"]=="open" and not pr["merged"],"current exact reviewed tuple")
 return records,out
def github_transport(path):
 return json.loads(subprocess.check_output(["gh","api","repos/"+a.REPO+"/"+path],timeout=20))
class FixedAdapter:
 def __init__(self,anchor,task,review,code_root,queue_bytes,inputs,mask,inventory,bias,predecessor):
  self.anchor=anchor;self.task=task;self.review=review;self.root=code_root;self.queue=queue_bytes
  self.args=(inputs,mask,inventory,bias,predecessor)
 def pre_reservation(self):
  # No writes to run root or registry and no tensor payload reads.
  trust=a.bind(self.task,self.review,self.anchor["refs"]["task"],self.anchor["refs"]["review"],self.queue)
  hooks=h.RealHooks(trust,self.task,self.review,self.queue,*self.args)
  g=h.g
  need(not hooks.root.exists(),"fresh successor run root")
  with w.locks(LOCKS) as locked:
   need([(p.stat().st_dev,p.stat().st_ino) for p in LOCKS]==[(64512,8278004),(64512,8276097)],"original lock inodes")
   g.live_readonly(ROOT,self.task["required_free_before_all_builds"])
   need(g.sha(h.SLICER)==h.SLICER_SHA,"exact slicer")
   paths=(hooks.paths["full128"],hooks.paths["compact96"])
   need(tuple(p.stat().st_size for p in paths)==(60159655456,45953803808),"exact model sizes")
   before={str(p):g.ident(p) for p in paths}
   sp=importlib.util.spec_from_file_location("pinned_header_slicer",h.SLICER);s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
   def deadline(signum,frame):raise TimeoutError("bounded header preflight")
   previous=signal.signal(signal.SIGALRM,deadline);signal.alarm(120)
   try:rec=h.v.header_check(*paths,hooks.mask,s,label_policy=h.v.LABEL_POLICY)
   finally:signal.alarm(0);signal.signal(signal.SIGALRM,previous)
   need(rec["tensor_descriptors_verified"]==766 and rec["source_header_sha256"]==self.task["source_header_sha256"] and rec["compact_header_sha256"]==self.task["compact_header_sha256"],"reviewed header pins")
   g.recheck(before);locked()
   print(json.dumps(dict(status="HEADER_PREFLIGHT_ONLY_NOT_TENSOR_BYTES",**rec),sort_keys=True),flush=True)
 def current_refs(self):
  records,refs=fetch_refs(self.anchor,github_transport);need(records=={"task":self.task,"review":self.review},"receipt content")
  return refs
 @contextlib.contextmanager
 def terminal_guard(self,out):
  root=P(self.anchor["run_root"])
  with w.locks(LOCKS) as locked:
   stage=mod("owned_terminal","owned-stage.py")
   seconds=min(3600,self.hooks.stage_seconds("canonical-terminal"))
   stage.run(lambda:e.validate_terminal(root,out,self.task["queue_sha256"],self.queue,require_native=True,native_hooks=self.hooks),root/"stages"/"canonical-terminal.json",seconds,locked,locked,lambda:{},lambda state:need(state=={},"terminal state"))
   locked();yield
 def execute(self,root,locks):
  need(root==P(self.anchor["run_root"]) and locks==LOCKS and root.is_relative_to(ROOT/"r27-mechanism-runs-v1"),"fixed run/locks")
  trust=a.bind(self.task,self.review,self.anchor["refs"]["task"],self.anchor["refs"]["review"],self.queue)
  adapter=self
  class FixedHooks(h.RealHooks):
   def preflight(self,stage):
    if stage=="initial":
     refs=adapter.current_refs();e.check(adapter.anchor,adapter.task,adapter.review,refs,adapter.root,time.time())
    super().preflight(stage)
  hooks=FixedHooks(trust,self.task,self.review,self.queue,*self.args)
  need(hooks.root==root,"hook root binding");self.hooks=hooks
  return w.run(self.queue,root,LOCKS,hooks)
def initialize(code_root,anchor,transport,inputs,mask,inventory,bias):
 bootstrap(code_root,anchor)
 records,refs=fetch_refs(anchor,transport)
 qb=(code_root/"successor-queue.json").read_bytes();prev=(code_root/"queue.json").read_bytes()
 task,review=records["task"],records["review"]
 need(task["code_manifest"]==anchor["code_manifest"]==review["code_manifest"] and (code_root/"bias-plan.json").read_bytes()==bias,"complete source inventory")
 adapter=FixedAdapter(anchor,task,review,code_root,qb,inputs,mask,inventory,bias,prev)
 return records,refs,adapter,qb
def prepare_entry(code_root,inputs,mask,inventory,bias):
 """Future reviewed caller only. No invocation in preparation; no real CLI."""
 anchor=load_anchor();records,refs,adapter,qb=initialize(code_root,anchor,github_transport,inputs,mask,inventory,bias)
 return e.dispatch(anchor,records["task"],records["review"],refs,code_root,adapter,time.time,qb)
def selftest():
 # Use exact packaged source files; all pins here are synthetic test anchors.
 root=P(__file__).resolve().parent
 pins={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in REQUIRED}
 bootstrap(root,dict(code_manifest=pins,required_code=sorted(REQUIRED)))
 # Fake transport only: no authenticated authority is minted and no live call.
 def comment(kind,i):
  v=dict(kind=kind,code_manifest=pins);body="```json\n"+a.canon(v).decode()+"\n```"
  raw=dict(id=i,issue_url="https://api.github.com/repos/"+a.REPO+"/issues/99",user=dict(login="synthetic"),body=body,updated_at="fixture")
  return raw,a.extract(raw,99,i,"synthetic",kind)[1]
 t,tr=comment("TASK",1);r,rr=comment("REVIEW",2);head="1"*40;tree="2"*40
 x=dict(code_manifest=pins,required_code=sorted(REQUIRED),head=head,tree=tree,refs=dict(task=tr,review=rr),github={k:dict(issue=99,comment_id=i,login="synthetic") for k,i in (("task",1),("review",2))})
 data={"issues/comments/1":t,"issues/comments/2":r,"git/commits/"+head:dict(sha=head,tree=dict(sha=tree)),"pulls/5":dict(head=dict(sha=head),state="open",merged=False)}
 assert fetch_refs(x,data.__getitem__)[1]==x["refs"]
 records,refs,adapter,qb=initialize(root,x,data.__getitem__,{}, {},b"synthetic", (root/"bias-plan.json").read_bytes())
 assert adapter.root==root and refs==x["refs"] and hashlib.sha256(qb).hexdigest()=="4b927480d538d2185082ce7205f08772bb949a1ffca20618cc36e52ff75e7fc9"
 for bad in (dict(pins,**{"bias-plan.json":"0"*64}),{k:v for k,v in pins.items() if k!="bias-plan.json"}):
  try:bootstrap(root,dict(code_manifest=bad,required_code=sorted(REQUIRED)))
  except ValueError:pass
  else:raise AssertionError("missing/edited package")
 for key,value in (("issues/comments/2",dict(r,updated_at="edited")),("pulls/5",dict(data["pulls/5"],head=dict(sha="3"*40)))):
  copy=dict(data);copy[key]=value
  try:fetch_refs(x,copy.__getitem__)
  except ValueError:pass
  else:raise AssertionError("edited/stale receipt")
 print("PASS fixed GitHub transport/tuple/edit checks; actual external authority and live adapter NOT_RUN")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
