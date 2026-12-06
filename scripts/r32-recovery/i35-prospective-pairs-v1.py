"""I35: prepare teacher-supervised prospective semantic pairs, never train exposed I32/I33."""
import pathlib as P,json,hashlib,sys
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";O=D/"i35-prospective-pairs-v1";U=R/"r32-i35-prospective-pairs-v1"
H="5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"
# Fixed source-only selection, base-source split. No Fusion outputs used.
FIT=("000536","001137","001128","001104","000641","000847","000926","000678","000012","000531","000262","000319")
HOLD=("001982","001139","000655","000603")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_bytes())
def dump(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
def prepare():
 c=read(D/"i34-prospective-supervision-v1/result.json","574a7d72ed900946664a8769d18beeec2745323d7eb7afea615602f2696742ec")
 assert len(c["files"])==111 and all(sha(R/n)==h for n,h in c["files"].items())
 p=F/"train-lineage.jsonl";assert sha(p)==c["train_sha256"];by={x["id"]:x for x in map(json.loads,p.read_text().splitlines())}
 eligible={x["id"]:x for x in c["rows"]};prior=set()
 for j in sorted(R.glob("r32-*/**/runs.jsonl")):
  for x in map(json.loads,j.read_text().splitlines()):
   i=x["id"].split(":")[0]
   if i in by:prior.add(i)
 ph={by[i]["source_sha256"] for i in prior};dev=F/"dev-lineage.jsonl";assert sha(dev)==c["dev_sha256"];dh={x["source_sha256"] for x in map(json.loads,dev.read_text().splitlines())}
 tp=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(tp)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";tok=Tokenizer.from_file(str(tp))
 rows=[];pairs=[];used=set()
 for group,ids in (("fit",FIT),("hold",HOLD)):
  for key in ids:
   i="gemini-scale01-my-zh-"+key;x=by[i];e=eligible[i];s=x["source"];h=x["source_sha256"]
   assert i not in prior and h not in ph|dh|used and e["prompt_match"] and e["finish"]=="eos" and e["source"]==s;used.add(h)
   if e["role"]=="future":a,b,newrole="ပါမယ်။","ပါ။","request"
   else:
    assert e["role"]=="request";a,b,newrole="ပါ။","ပါမယ်။","future"
   assert s.endswith(a);new=s[:-len(a)]+b
   prompt=x["input_ids"][:x["response_start"]];full=tok.decode(prompt,skip_special_tokens=False)
   assert full.count(s)==1 and tok.encode(full,add_special_tokens=False).ids==prompt
   changed=full.replace(s,new);np=tok.encode(changed,add_special_tokens=False).ids
   assert np!=prompt and len(np)<=512 and tok.decode(np,skip_special_tokens=False)==changed
   rows.append(dict(id=i+":contrast",direction="my-zh",source=new,prompt_ids=np,reference="",source_id=i,role=newrole,split=group))
   pairs.append(dict(id=i,split=group,source=s,source_sha256=h,contrast=new,original_role=e["role"],contrast_role=newrole,original_teacher_text=e["teacher_text"],original_frozen_target=e["frozen_target"]))
 assert len(rows)==len(used)==16
 O.mkdir(mode=0o700);dump(O/"panel.json",dict(rows=rows,status="I35_TEACHER_SUPERVISION_CANDIDATE_ONLY"))
 dump(O/"contract.json",dict(rows=pairs,panel_sha256=sha(O/"panel.json"),census_sha256=sha(D/"i34-prospective-supervision-v1/result.json"),limits="12 fit and 4 hold base-source pairs frozen before generation; altered source meaning intentionally changes prospective role; no inherited reference, no training until both source-grounded labels and full facts reviewed. Hold is internal, not independent release test. Original raw teacher evidence reused."))
 plan=read(D/"i32-speech-act-v1/teacher-eval-plan-v2.json","2b29b16b2305529febdaef44a9a4899178e5946f5289b9f25a22b4b6461a32fe")
 assert len(plan["models"])==1 and plan["models"][0]["sha256"]==H and plan["models"][0]["n_cpu_moe"]==14
 plan.update(run_root=str(U),panel=str(O/"panel.json"),panel_sha256=sha(O/"panel.json"),rows=16,max_requests=17,note="I35 contrast-only teacher generation; historical originals reused; no qualification")
 dump(O/"eval-plan.json",plan);print("I35_PREPARED",sha(O/"panel.json"),sha(O/"contract.json"),sha(O/"eval-plan.json"),flush=True)
def analyze():
 p=read(O/"panel.json");c=read(O/"contract.json");assert c["panel_sha256"]==sha(O/"panel.json")
 done=read(U/"complete.json");r=read(U/"result.json",done["result_sha256"]);assert done["requests"]==17 and r["rows"]==16
 root=U/"teacher";j=root/"runs.jsonl";assert sha(j)==r["metrics"]["teacher"]["journal_sha256"]
 by={x["id"]:x for x in p["rows"]};seen={};files={};requests={}
 for x in map(json.loads,j.read_text().splitlines()):
  assert x["model_sha256"]==H and x["direction"]=="my-zh";f=root/x["request_directory"]
  for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):
   assert sha(f/n)==x[k];files[str((f/n).relative_to(R))]=x[k]
  a=read(f/"request.json");b=read(f/"response.json");i=x["id"]
  assert a["prompt"]==by[i]["prompt_ids"] and a["temperature"]==0 and a["top_k"]==1 and b["tokens"]==x["raw_tokens"] and b["content"].strip()==x["text"].strip()
  if x["repeat"]:assert seen[i]["tokens"]==b["tokens"] and seen[i]["text"]==b["content"] and requests[i]==a;continue
  assert i not in seen;seen[i]=dict(tokens=b["tokens"],text=b["content"],finish=x["finish"]);requests[i]=a
 assert len(files)==51 and set(seen)==set(by)
 out=[dict(**x,contrast_teacher_text=seen[x["id"]+":contrast"]["text"],finish=seen[x["id"]+":contrast"]["finish"]) for x in c["rows"]]
 dump(O/"result.json",dict(status="I35_ACTUAL_TEACHER_CANDIDATES_REVIEW_REQUIRED",rows=out,files=files,contract_sha256=sha(O/"contract.json"),eval_result_sha256=done["result_sha256"],limits=c["limits"]))
 print("I35_RESULT",sha(O/"result.json"),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
