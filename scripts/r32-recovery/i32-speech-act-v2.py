"""I32 source-minimal speech-act contrast, no training, no output edit."""
import pathlib as P,json,hashlib,sys
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";O=D/"i32-speech-act-v1";U=R/"r32-i32-speech-act-v1"
MODELS={"fusion":"a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170","teacher":"5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"}
CASES={
"001026":("ပို့ပေးလိုက်ပါ။","ပို့ပေးလိုက်ပါပြီ။","request","completed"),
"001191":("အတည်ပြုပေးပါ။","အတည်ပြုပေးပါမယ်။","request","future_commitment"),
"000851":("စာပို့ပေးပါ။","စာပို့ပေးပါပြီ။","request","completed"),
"001121":("ပြန်ဖြည့်ပေးလိုက်တယ်။","ပြန်ဖြည့်ပေးလိုက်ပါ။","completed","request")}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_bytes())
def dump(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
def prepare():
 p=F/"train-lineage.jsonl";assert sha(p)=="81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018"
 by={r["id"]:r for r in map(json.loads,p.read_text().splitlines())};assert len(by)==2000
 tp=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(tp)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";t=Tokenizer.from_file(str(tp))
 rows=[];pairs=[]
 for k,(a,b,old_role,new_role) in CASES.items():
  id="gemini-scale01-my-zh-"+k;r=by[id];old=r["source"];assert old.endswith(a) and old.count(a)==1 and hashlib.sha256(old.encode()).hexdigest()==r["source_sha256"]
  new=old[:-len(a)]+b;p=r["input_ids"][:r["response_start"]];full=t.decode(p,skip_special_tokens=False)
  assert full.count(old)==1 and t.encode(full,add_special_tokens=False).ids==p
  changed=full.replace(old,new);np=t.encode(changed,add_special_tokens=False).ids
  assert t.decode(np,skip_special_tokens=False)==changed and np!=p and len(np)<=512
  # No inherited reference on changed semantic source; empty references prevent misleading scoring.
  for variant,src,ids,role in (("original",old,p,old_role),("contrast",new,np,new_role)):
   rows.append(dict(id=id+":"+variant,direction="my-zh",source=src,prompt_ids=ids,reference="",role=role,source_id=id))
  pairs.append(dict(id=id,source=old,contrast=new,original_role=old_role,contrast_role=new_role,original_reference=r["target"]))
 O.mkdir(mode=0o700);dump(O/"panel.json",dict(rows=rows,status="I32_SPEECH_ACT_CONTRAST_DIAGNOSTIC_ONLY"))
 dump(O/"contract.json",dict(rows=pairs,panel_sha256=sha(O/"panel.json"),limits="Four exposed TRAIN sources: two known request errors, two controls. Change only final verbal suffix; semantic contrast intentionally changes speech act. Evaluate recipient request vs completed action vs future commitment; do not infer omitted subject or use original reference for contrast. Not source-distinct transfer or independent qualification."))
 print("I32_PREPARED",sha(O/"panel.json"),sha(O/"contract.json"),flush=True)
def analyze():
 p=read(O/"panel.json");s=read(O/"contract.json");assert s["panel_sha256"]==sha(O/"panel.json")
 T=R/"r32-i32-speech-act-teacher-v2";c=read(T/"complete.json");r=read(T/"result.json",c["result_sha256"]);assert c["requests"]==9 and r["rows"]==8
 by={x["id"]:x for x in p["rows"]};files={};arms={};reqs={}
 for arm,h in MODELS.items():
  root=(U if arm=="fusion" else T)/arm;j=root/"runs.jsonl";assert sha(j)==("82cae4e984a91ee9145d057bd1a8ee61846456d93eede0008da990b44d36bdfe" if arm=="fusion" else r["metrics"][arm]["journal_sha256"]);assert read(root/"complete.json")["requests"]==9;seen={};requests={}
  for x in map(json.loads,j.read_text().splitlines()):
   assert x["model_sha256"]==h and x["direction"]=="my-zh";f=root/x["request_directory"]
   for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):
    assert sha(f/n)==x[k];files[str((f/n).relative_to(R))]=x[k]
   a=read(f/"request.json");b=read(f/"response.json")
   assert a["prompt"]==by[x["id"]]["prompt_ids"] and a["temperature"]==0 and a["top_k"]==1 and b["tokens"]==x["raw_tokens"] and b["content"].strip()==x["text"].strip()
   if x["repeat"]:assert seen[x["id"]]["tokens"]==b["tokens"] and seen[x["id"]]["text"]==b["content"] and requests[x["id"]]==a;continue
   assert x["id"] not in seen;seen[x["id"]]=dict(tokens=b["tokens"],text=b["content"],finish=x["finish"],response_sha256=x["response_sha256"]);requests[x["id"]]=a
  assert set(seen)==set(by);arms[arm]=seen;reqs[arm]=requests
 assert len(files)==54
 for i in by:assert reqs["fusion"][i]==reqs["teacher"][i]
 out=[]
 for x in s["rows"]:
  i=x["id"]
  for a in MODELS:assert {k:v for k,v in reqs[a][i+":original"].items() if k!="prompt"}=={k:v for k,v in reqs[a][i+":contrast"].items() if k!="prompt"}
  out.append(dict(**x,arms={a:{v:{k:q for k,q in arms[a][i+":"+v].items() if k!="tokens"} for v in ("original","contrast")} for a in MODELS}))
 dump(O/"result-v2.json",dict(status="I32_ACTUAL_SPEECH_ACT_CONTRAST",rows=out,files=files,contract_sha256=sha(O/"contract.json"),eval_result_sha256=c["result_sha256"],limits=s["limits"]+" Teacher uses historical n_cpu_moe=14; Fusion full offload. Exact request match, not identical numerical placement. Original teacher loading OOM retained; completed Fusion reused."))
 print("I32_RESULT",sha(O/"result-v2.json"),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
