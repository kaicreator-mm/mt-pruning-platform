"""I31 fixed source-distinct paired Myanmar-digit script conversion, diagnostic only."""
import pathlib as P,json,hashlib,re,sys,collections
from tokenizers import Tokenizer
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";O=D/"i31-myanmar-digit-pair-v1";U=R/"r32-i31-myanmar-digit-pair-v1"
MODEL="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
TRANS=str.maketrans("၀၁၂၃၄၅၆၇၈၉","0123456789")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_bytes())
def dump(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
def prepare():
 p=F/"train-lineage.jsonl";assert sha(p)=="81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018"
 by={r["id"]:r for r in map(json.loads,p.read_text().splitlines())};assert len(by)==2000
 prior=set();pins={}
 # Exclude every frozen TRAIN source observed in existing R32 evaluation journals.
 # Read identity only for selection, never previous output, score or error.
 for j in sorted(R.glob("r32-*/**/runs.jsonl")):
  if j.is_relative_to(U):continue
  pins[str(j.relative_to(R))]=sha(j)
  for line in j.read_text().splitlines():
   x=json.loads(line);i=x.get("id")
   if i in by:prior.add(i)
 prior_hashes={by[i]["source_sha256"] for i in prior}
 tp=R/"hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json"
 assert sha(tp)=="ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7";t=Tokenizer.from_file(str(tp))
 candidates=collections.defaultdict(list);counts=collections.Counter()
 for r in by.values():
  old=r["source"]
  if r["direction"]!="my-zh" or not re.search("[၀-၉]",old):continue
  counts["marker"]+=1
  if r["id"] in prior or r["source_sha256"] in prior_hashes:counts["prior_excluded"]+=1;continue
  assert hashlib.sha256(old.encode()).hexdigest()==r["source_sha256"]
  # Source-only strata; classification is a selection heuristic, not gold.
  k="money" if re.search("ကျပ်|ယွမ်|ဒေါ်လာ|ငွေ|ဈေး",old) else "time" if re.search("နာရီ|မိနစ်|ခုနှစ်|ရက်|လပိုင်း|လတွင်|လမှာ|လနေ့",old) else "other"
  new=old.translate(TRANS);prompt=r["input_ids"][:r["response_start"]]
  full=t.decode(prompt,skip_special_tokens=False)
  if full.count(old)!=1 or t.encode(full,add_special_tokens=False).ids!=prompt:counts["roundtrip_excluded"]+=1;continue
  changed=full.replace(old,new);newp=t.encode(changed,add_special_tokens=False).ids
  if t.decode(newp,skip_special_tokens=False)!=changed or newp==prompt or len(newp)>512:counts["roundtrip_excluded"]+=1;continue
  assert len(new)==len(old) and all(a==b or (a in "၀၁၂၃၄၅၆၇၈၉" and a.translate(TRANS)==b) for a,b in zip(old,new))
  candidates[k].append(dict(id=r["id"],stratum=k,domain=r["domain"],source=old,normalized=new,reference=r["target"],source_sha256=r["source_sha256"],original_prompt=prompt,normalized_prompt=newp))
 assert counts["marker"]==99
 selected=[];used=set()
 for k in ("money","time","other"):
  for r in sorted(candidates[k],key=lambda x:hashlib.sha256(("I31-fixed-v1:"+x["source_sha256"]).encode()).hexdigest()):
   if r["source_sha256"] in used:continue
   selected.append(r);used.add(r["source_sha256"])
   if sum(x["stratum"]==k for x in selected)==4:break
 assert len(selected)==12 and len(used)==12
 rows=[]
 for r in selected:
  for arm in ("original","normalized"):
   rows.append(dict(id=r["id"]+":"+arm,direction="my-zh",source=r["source"] if arm=="original" else r["normalized"],reference=r["reference"],prompt_ids=r[arm+"_prompt"],source_id=r["id"],arm=arm))
 O.mkdir(mode=0o700);dump(O/"panel.json",dict(status="I31_FROZEN_PAIRED_DIAGNOSTIC_ONLY",rows=rows))
 dump(O/"selection.json",dict(rows=selected,counts=dict(counts),candidate_strata={k:len(v) for k,v in candidates.items()},prior_journal_pins=pins,prior_train_ids=len(prior),panel_sha256=sha(O/"panel.json"),limits="Frozen TRAIN only, disjoint from prior R32 evaluation journal IDs/source hashes. No native data, no outcome-based selection. 4 per source-only stratum, not representative prevalence or independent gold."))
 print("I31_PREPARED",sha(O/"panel.json"),sha(O/"selection.json"),dict(counts),flush=True)
def analyze():
 p=read(O/"panel.json");s=read(O/"selection.json");assert s["panel_sha256"]==sha(O/"panel.json")
 c=read(U/"complete.json");r=read(U/"result.json",c["result_sha256"]);assert c["requests"]==25 and r["rows"]==24
 root=U/"fusion";j=root/"runs.jsonl";assert sha(j)==r["metrics"]["fusion"]["journal_sha256"]
 by={x["id"]:x for x in p["rows"]};seen={};files={};reqs={}
 for x in map(json.loads,j.read_text().splitlines()):
  assert x["model_sha256"]==MODEL and x["direction"]=="my-zh";f=root/x["request_directory"]
  for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):
   assert sha(f/n)==x[k];files[str((f/n).relative_to(R))]=x[k]
  a=read(f/"request.json");b=read(f/"response.json")
  assert a["prompt"]==by[x["id"]]["prompt_ids"] and a["temperature"]==0 and a["top_k"]==1 and b["tokens"]==x["raw_tokens"] and b["content"].strip()==x["text"].strip()
  if x["repeat"]:assert seen[x["id"]]["tokens"]==b["tokens"] and seen[x["id"]]["text"]==b["content"] and reqs[x["id"]]==a;continue
  assert x["id"] not in seen
  seen[x["id"]]=dict(tokens=b["tokens"],text=b["content"],finish=x["finish"],response_sha256=x["response_sha256"]);reqs[x["id"]]=a
 assert len(files)==75 and set(seen)==set(by)
 out=[]
 for x in s["rows"]:
  i=x["id"];a,b=(reqs[i+":"+k] for k in ("original","normalized"))
  assert {k:v for k,v in a.items() if k!="prompt"}=={k:v for k,v in b.items() if k!="prompt"}
  out.append(dict(**{k:v for k,v in x.items() if not k.endswith("_prompt")},arms={k:{q:v for q,v in seen[i+":"+k].items() if q!="tokens"} for k in ("original","normalized")},token_exact=seen[i+":original"]["tokens"]==seen[i+":normalized"]["tokens"]))
 dump(O/"result.json",dict(status="I31_ACTUAL_PAIRED_SOURCE_SCRIPT_DIAGNOSTIC",rows=out,files=files,selection_sha256=sha(O/"selection.json"),eval_result_sha256=c["result_sha256"],limits=s["limits"]+" Source-grounded manual review required. No automatic input policy, output edit or training."))
 print("I31_RESULT",sha(O/"result.json"),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
