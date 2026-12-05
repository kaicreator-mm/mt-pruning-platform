"""I27 deployment-profile witness: original prompts, historical greedy references, no forced tokens."""
import pathlib as P,json,hashlib,sys,math
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i27-incremental-witness-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def dump(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
MODELS={"ce":("be7c36121e09c44f6cd1c68b24ff15ecb41b6acfb9a60eefda358b0968bc6bf7","05b4136a698ac575c29ddeac31821928c8473f437fdfa1cdf1f07409e12d9bd8"),"first":("a63326b07758ee4bdca6944e10ce0776908c3dd1d5d9ba06a721ae8d89eb3e11","75ec6bef4fe14206ed02c1842d86785863387163b141547a3ae60a04c7d8ea8e")}
IDS=("direct-dev:zh-my:298","direct-dev:zh-my:866","direct-dev:my-zh:703")
def prepare():
 rows=read(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")["rows"]
 by={r["id"]:r for r in rows};out={}
 for arm,(model,jhash) in MODELS.items():
  root=R/"r32-i25-first-native200-v1"/arm;j=root/"runs.jsonl";assert sha(j)==jhash
  rec={r["id"]:r for r in map(json.loads,j.read_text().splitlines()) if not r["repeat"]};v=[]
  for id in IDS:
   r=rec[id];assert r["model_sha256"]==model;f=root/r["request_directory"];files={}
   for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):
    p=f/n;assert sha(p)==r[k];files[str(p.relative_to(R))]=r[k]
   req=read(f/"request.json");res=read(f/"response.json")
   assert req["prompt"]==by[id]["prompt_ids"] and req["temperature"]==0 and req["top_k"]==1
   assert res["tokens"]==r["raw_tokens"] and res["content"].strip()==r["text"].strip()
   assert r["finish"] in ("eos","length")
   assert len(res["tokens"])<=640 and (r["finish"]=="eos")== (res["tokens"][-1]==120025)
   v.append(dict(id=id,prompt=req["prompt"],expected=res["tokens"],finish=r["finish"],files=files,prompt_n=res.get("timings",{}).get("prompt_n"),tokens_cached=res.get("tokens_cached"),cache_prompt=req.get("cache_prompt")))
  out[arm]=v
 assert all(x["prompt"]==y["prompt"] for x,y in zip(out["ce"],out["first"]))
 O.mkdir(mode=0o700)
 for arm,rs in out.items():
  with (O/(arm+".txt")).open("x") as f:f.write(str(len(rs))+"\n"+"".join(f"{len(r['prompt'])} {len(r['expected'])}\n"+" ".join(map(str,r["prompt"]+r["expected"]))+"\n" for r in rs))
 dump(O/"plan.json",dict(status="I27_ORIGINAL_PROMPT_INCREMENTAL_WITNESS_DIAGNOSTIC_ONLY",rows=out,models=MODELS,inputs={a:sha(O/(a+".txt")) for a in out},limits="New fresh context direct llama API, not identical to historical server slot/cache/sampler. Full offload and batch profile matched; no causal conclusion without exact witness. Native data diagnostic only."))
 print("I27_PREPARE",sha(O/"plan.json"),flush=True)
def analyze():
 p=read(O/"plan.json");out=[];files={}
 for arm,rs in p["rows"].items():
  assert sha(O/(arm+".txt"))==p["inputs"][arm]
  assert {f.name for f in (O/arm).glob("*.json")}=={f"{i}.json" for i in range(len(rs))}
  for i,r in enumerate(rs):
   f=O/arm/f"{i}.json";z=read(f);files[str(f.relative_to(O))]=sha(f)
   steps=z["steps"];n=z["matched"];assert z["expected_count"]==len(r["expected"]) and len(steps)==n+int(z["mismatch"])
   for k,x in enumerate(steps):
    assert x["position"]==k and x["expected"]==r["expected"][k] and (x["expected"]==x["argmax"])==(k<n)
    assert all(math.isfinite(x[t]) and x[t]>=0 for t in ("expected_gap","top2_gap"))
   exact=n==len(r["expected"]) and not z["mismatch"] and z["eos"]==(r["finish"]=="eos")
   out.append(dict(id=r["id"],arm=arm,exact=exact,matched=n,expected_count=len(r["expected"]),first_mismatch=steps[-1] if z["mismatch"] else None,history_prompt_n=r["prompt_n"],history_tokens_cached=r["tokens_cached"],history_cache_prompt=r["cache_prompt"]))
 dump(O/"result.json",dict(status="I27_ACTUAL_INCREMENTAL_WITNESS",rows=out,files=files,plan_sha256=sha(O/"plan.json"),limits=p["limits"]))
 print("I27_RESULT",sha(O/"result.json"),json.dumps(out),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
