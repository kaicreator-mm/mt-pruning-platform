"""I34: source-only prospective speech-act supervision census, no GPU, no training."""
import collections,json,hashlib,pathlib as P,re
R=P.Path.home()/".cache/mt-pruning"
F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen"
O=R/"r32-capability-recovery-v2/i34-prospective-supervision-v1"
H="5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()]
def role(s):
 for k,pat in (("future",r"ပေး(?:လိုက်)?ပါမယ်။$"),("completed",r"ပေး(?:လိုက်)?ပါပြီ။$|ပေးလိုက်တယ်။$"),("request",r"ပေး(?:လိုက်)?ပါ။$")):
  if re.search(pat,s):return k
 return None
def main():
 p=F/"train-lineage.jsonl";assert sha(p)=="81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018"
 data=rows(p);by={x["id"]:x for x in data};assert len(data)==len(by)==2000
 prior=set();pins={}
 for j in sorted(R.glob("r32-*/**/runs.jsonl")):
  pins[str(j.relative_to(R))]=sha(j)
  for x in rows(j):
   i=x["id"].split(":")[0]
   if i in by:prior.add(i)
 ph={by[i]["source_sha256"] for i in prior}
 # Also exclude exact source hashes present in frozen DEV. Not independent release protection.
 dev=F/"dev-lineage.jsonl";dh={x["source_sha256"] for x in rows(dev)}
 candidates={};counts=collections.Counter();used=set()
 for x in sorted(data,key=lambda x:x["source_sha256"]):
  if x["direction"]!="my-zh":continue
  k=role(x["source"])
  if k is None:continue
  counts[k+":marker"]+=1
  h=x["source_sha256"];assert hashlib.sha256(x["source"].encode()).hexdigest()==h
  if x["id"] in prior or h in ph or h in dh or h in used:counts[k+":excluded"]+=1;continue
  candidates[x["id"]]=(k,x);used.add(h)
 # Selection uses source only. Teacher records are joined after selection; not treated as gold.
 teachers={};teacherpins={}
 for j in sorted(R.glob("r31-wave01-k128-b*/K128_Q4/runs.jsonl")):
  teacherpins[str(j.relative_to(R))]=sha(j)
  for x in rows(j):
   if x["id"] not in candidates or x["repeat"]:continue
   assert x["id"] not in teachers and x["model_sha256"]==H
   teachers[x["id"]]=(j,x)
 out=[];files={}
 for i,(k,x) in candidates.items():
  if i not in teachers:counts[k+":missing_teacher"]+=1;continue
  j,t=teachers[i];f=j.parent/t["request_directory"]
  for n,field in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):
   assert sha(f/n)==t[field];files[str((f/n).relative_to(R))]=t[field]
  a=json.loads((f/"request.json").read_bytes());b=json.loads((f/"response.json").read_bytes())
  assert a["temperature"]==0 and a["top_k"]==1 and b["tokens"]==t["raw_tokens"] and b["content"].strip()==t["text"].strip()
  # Exact prompt match; if different, keep as held rather than join on ID alone.
  matched=a["prompt"]==x["input_ids"][:x["response_start"]]
  counts[k+":prompt_match" if matched else k+":prompt_hold"]+=1
  counts[k+":eos" if t["finish"]=="eos" else k+":non_eos"]+=1
  out.append(dict(id=i,role=k,source=x["source"],source_sha256=x["source_sha256"],domain=x["domain"],frozen_target=x["target"],frozen_teacher=x["teacher"],teacher_text=t["text"],finish=t["finish"],prompt_match=matched))
 assert len(files)==3*len(out)
 O.mkdir(mode=0o700)
 result=dict(status="I34_ACTUAL_SOURCE_CENSUS_REVIEW_REQUIRED",counts=dict(counts),prior_ids=len(prior),prior_journals=pins,teacher_journals=teacherpins,train_sha256=sha(p),dev_sha256=sha(dev),files=files,rows=out,limits="Narrow suffix candidates only; source-grounded role and full fact review required; no prevalence, training admission or independent qualification.")
 with (O/"result.json").open("x") as f:json.dump(result,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
 print(json.dumps({k:v for k,v in result.items() if k not in ("files","prior_journals","teacher_journals")},ensure_ascii=False))
 print("I34_RESULT",sha(O/"result.json"),"RAW_FILES",len(files))
if __name__=="__main__":main()
