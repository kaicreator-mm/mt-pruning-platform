"""Fixed external-authority entry preparation. Never creates authority anchors.
No real CLI; actual authority account/ACL and live native runtime remain separate gates."""
import pathlib,sys,json,hashlib,importlib.util,subprocess,time,os,stat
P=pathlib.Path
def mod(n,f):
 s=importlib.util.spec_from_file_location(n,P(__file__).with_name(f));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
e=mod("entry","canonical-entry.py");a=mod("authority","authority-loader.py");h=mod("hooks","real-wave-hooks.py");w=mod("wave","wave-orchestrator.py")
ROOT=P("/home/cc/.cache/mt-pruning")
ANCHOR=P("/etc/mt-pruning/r27-authority/anchor.json")
REGISTRY=P("/var/lib/mt-pruning-authority/r27-mechanism.sqlite")
LOCKS=[ROOT/"r23-admissions/pipeline.lock",ROOT/"r23-admissions/batch.lock"]
REQUIRED={"canonical-entry.py","fixed-entry-preparation.py","authority-loader.py","admission-contract.py","real-wave-hooks.py","runtime-gates.py","masked-builder.py","stream-patch.py","compact-byte-verification.py","input-binding.py","trajectory.py","observed-validation.py","noop-comparator.py","wave-orchestrator.py","owned-stage.py","supervised-wave.py","bound-trace.py","native-evidence.py","trace-runner-v3.cpp","observer-evidence-v3.hpp","successor-queue.json","queue.json","bias-plan.json"}
def need(v,m):
 if not v:raise ValueError(m)
def load_anchor():
 # Provisioning is deliberately not implemented: independent authority must
 # own and authenticate this store outside optimizer's write access.
 need(ANCHOR==ANCHOR.resolve() and ANCHOR.is_file() and not ANCHOR.is_symlink(),"canonical anchor")
 st=ANCHOR.stat();need(st.st_uid!=os.geteuid() and stat.S_IMODE(st.st_mode)&0o022==0,"external authority owner/mode")
 x=json.loads(ANCHOR.read_bytes());need(x["registry"]==str(REGISTRY) and x["root"]==str(ROOT) and x["locks"]==list(map(str,LOCKS)) and set(x["required_code"])==REQUIRED,"fixed scope")
 return x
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
 def current_refs(self):
  records,refs=fetch_refs(self.anchor,github_transport);need(records=={"task":self.task,"review":self.review},"receipt content")
  return refs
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
  need(hooks.root==root,"hook root binding")
  return w.run(self.queue,root,LOCKS,hooks)
def prepare_entry(code_root,inputs,mask,inventory,bias):
 """Future reviewed caller only. No invocation in preparation; no real CLI."""
 anchor=load_anchor();records,refs=fetch_refs(anchor,github_transport)
 qb=(code_root/"successor-queue.json").read_bytes();prev=(code_root/"queue.json").read_bytes()
 task,review=records["task"],records["review"]
 need(set(task["code_manifest"])==REQUIRED and (code_root/"bias-plan.json").read_bytes()==bias,"complete source inventory")
 adapter=FixedAdapter(anchor,task,review,code_root,qb,inputs,mask,inventory,bias,prev)
 return e.dispatch(anchor,task,review,refs,code_root,adapter,time.time,qb)
def selftest():
 # Fake transport only: no authenticated authority is minted and no live call.
 def comment(kind,i):
  v=dict(kind=kind);body="```json\n"+a.canon(v).decode()+"\n```"
  raw=dict(id=i,issue_url="https://api.github.com/repos/"+a.REPO+"/issues/99",user=dict(login="synthetic"),body=body,updated_at="fixture")
  return raw,a.extract(raw,99,i,"synthetic",kind)[1]
 t,tr=comment("TASK",1);r,rr=comment("REVIEW",2);head="1"*40;tree="2"*40
 x=dict(head=head,tree=tree,refs=dict(task=tr,review=rr),github={k:dict(issue=99,comment_id=i,login="synthetic") for k,i in (("task",1),("review",2))})
 data={"issues/comments/1":t,"issues/comments/2":r,"git/commits/"+head:dict(sha=head,tree=dict(sha=tree)),"pulls/5":dict(head=dict(sha=head),state="open",merged=False)}
 assert fetch_refs(x,data.__getitem__)[1]==x["refs"]
 for key,value in (("issues/comments/2",dict(r,updated_at="edited")),("pulls/5",dict(data["pulls/5"],head=dict(sha="3"*40)))):
  copy=dict(data);copy[key]=value
  try:fetch_refs(x,copy.__getitem__)
  except ValueError:pass
  else:raise AssertionError("edited/stale receipt")
 print("PASS fixed GitHub transport/tuple/edit checks; actual external authority and live adapter NOT_RUN")
if __name__=="__main__":need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
