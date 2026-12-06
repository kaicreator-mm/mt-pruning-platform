"""I30 source-form equivalence diagnostic, no training or output rewriting."""
import pathlib as P,json,hashlib,collections,re,sys
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";O=D/"i30-source-form-v1";U=R/"r32-i30-source-form-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_bytes())
def dump(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
MODEL="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
JOURNALS={"r32-p0-risk-source-fusion-v1":"f7621472aac0efb7f123af3e6b62dde9f7c80ed86fbc989b45c401916843c22d","r32-i25-source-screen-v1":"01c26501c7d30d80bffd31ee9ad0bd3f4e940c7392f3e02d4bd689cc8e58c5cd"}
# Source-equivalent, hand-verified local edit only. No target-dependent output replacements.
CASES={
"zh-my-000787":("r32-p0-risk-source-fusion-v1",[("四百二十元","420元"),("一千三百六十元","1360元")],"recovery","420 and 1360 CNY, preserve EXP-3094 and two nights"),
"zh-my-000359":("r32-i25-source-screen-v1",[("1,480","1480"),("1,258","1258")],"recovery","1480 and 1258 CNY; discount unchanged"),
"zh-my-001355":("r32-i25-source-screen-v1",[("15日","十五日")],"recovery","15 days; article 7.3 unchanged"),
"zh-my-001357":("r32-i25-source-screen-v1",[("3.2元","三点二元")],"retention","3.2 CNY per square meter; room 1402 unchanged"),
"my-zh-000553":("r32-i25-source-screen-v1",[],"recovery","1850 CNY"),
"my-zh-000657":("r32-i25-source-screen-v1",[],"recovery","34500 CNY and 30 percent"),
"my-zh-000753":("r32-i25-source-screen-v1",[],"retention","62500 MMK"),
"my-zh-000082":("r32-p0-risk-source-fusion-v1",[],"retention","07:15, flight UB-304")}
TRANS=str.maketrans("၀၁၂၃၄၅၆၇၈၉","0123456789")
def raw(root,r,prompt):
 assert r["model_sha256"]==MODEL
 f=root/r["request_directory"]
 for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):assert sha(f/n)==r[k]
 a=read(f/"request.json");b=read(f/"response.json")
 assert a["prompt"]==prompt and a["temperature"]==0 and a["top_k"]==1 and b["tokens"]==r["raw_tokens"] and b["content"].strip()==r["text"].strip()
 return a,b
def prepare():
 p=F/"train-lineage.jsonl";assert sha(p)=="81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018"
 by={r["id"]:r for r in map(json.loads,p.read_text().splitlines())};assert len(by)==2000
 tp=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(tp)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";t=Tokenizer.from_file(str(tp))
 js={}
 for name,h in JOURNALS.items():
  j=R/name/"fusion/runs.jsonl";assert sha(j)==h;js[name]={r["id"]:r for r in map(json.loads,j.read_text().splitlines()) if not r["repeat"]}
 rows=[];base=[]
 for short,(name,edits,role,fact) in CASES.items():
  id="gemini-scale01-"+short;r=by[id];old=r["source"];new=old
  assert hashlib.sha256(old.encode()).hexdigest()==r["source_sha256"]
  if r["direction"]=="my-zh":new=old.translate(TRANS)
  else:
   for a,b in edits:assert new.count(a)==1;new=new.replace(a,b)
  assert new!=old
  prompt=r["input_ids"][:r["response_start"]];a,b=raw(R/name/"fusion",js[name][id],prompt)
  # Round-trip original serialized prompt first; do not change system/user template.
  full=t.decode(prompt,skip_special_tokens=False);assert full.count(old)==1,(id,"source mismatch")
  assert t.encode(full,add_special_tokens=False).ids==prompt,(id,"prompt roundtrip")
  changed=full.replace(old,new);newp=t.encode(changed,add_special_tokens=False).ids
  assert t.decode(newp,skip_special_tokens=False)==changed and newp!=prompt and len(newp)<=512
  rows.append(dict(id=id,direction=r["direction"],source=new,reference=r["target"],prompt_ids=newp,role=role,fact=fact))
  base.append(dict(id=id,original_source=old,changed_source=new,original_prompt=prompt,changed_prompt=newp,baseline_text=b["content"],baseline_tokens=b["tokens"],baseline_finish=js[name][id]["finish"],baseline_response_sha256=js[name][id]["response_sha256"],baseline_request_sha256=js[name][id]["request_sha256"],baseline_server_log_sha256=js[name][id]["server_log_sha256"],root=name,role=role,fact=fact))
 counts={d:dict(n=sum(r["direction"]==d for r in by.values()),ascii_digit=sum(r["direction"]==d and bool(re.search(r"[0-9]",r["source"])) for r in by.values()),myanmar_digit=sum(r["direction"]==d and bool(re.search(r"[၀-၉]",r["source"])) for r in by.values())) for d in ("zh-my","my-zh")}
 O.mkdir(mode=0o700)
 dump(O/"panel.json",dict(rows=rows,status="I30_SOURCE_EQUIVALENCE_DIAGNOSTIC_ONLY"))
 dump(O/"baseline.json",dict(rows=base,panel_sha256=sha(O/"panel.json"),source_marker_counts=counts,limits="Eight selected historical TRAIN sources; local equivalent numeric notation only. No universal normalization claim. Baseline raw files verified; not new independent test."))
 print("I30_PREPARED",sha(O/"panel.json"),sha(O/"baseline.json"),counts,flush=True)
def analyze():
 p=read(O/"panel.json");b=read(O/"baseline.json");assert b["panel_sha256"]==sha(O/"panel.json")
 c=read(U/"complete.json");r=read(U/"result.json",c["result_sha256"]);assert c["requests"]==10 and r["rows"]==8
 root=U/"fusion";j=root/"runs.jsonl";assert sha(j)==r["metrics"]["fusion"]["journal_sha256"]
 by={x["id"]:x for x in p["rows"]};seen={};files={}
 for x in map(json.loads,j.read_text().splitlines()):
  a,z=raw(root,x,by[x["id"]]["prompt_ids"])
  for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):files[str((root/x["request_directory"]/n).relative_to(R))]=x[k]
  if x["repeat"]:assert seen[x["id"]]["tokens"]==z["tokens"] and seen[x["id"]]["text"]==z["content"];continue
  assert x["id"] not in seen
  seen[x["id"]]=dict(tokens=z["tokens"],text=z["content"],finish=x["finish"],response_sha256=x["response_sha256"])
 assert len(files)==30 and set(seen)==set(by)
 out=[dict(**{k:v for k,v in x.items() if k not in ("baseline_tokens","original_prompt","changed_prompt")},variant={k:v for k,v in seen[x["id"]].items() if k!="tokens"},variant_tokens=len(seen[x["id"]]["tokens"])) for x in b["rows"]]
 dump(O/"result.json",dict(status="I30_ACTUAL_SOURCE_FORM_DIAGNOSTIC",rows=out,files=files,source_marker_counts=b["source_marker_counts"],eval_result_sha256=c["result_sha256"],limits="Selected diagnostic only. Manual review full numeric roles and unchanged facts; no automatic promotion, no external memory or output rewrite."))
 print("I30_RESULT",sha(O/"result.json"),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
