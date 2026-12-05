"""I26B one-token branch swap: diagnostic only, no parameter or decoder changes."""
import hashlib,json,sys
from pathlib import Path
R=Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i26-branch-v1";U=R/"r32-i26-branch-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def dump(p,d):
 with p.open("x") as f:json.dump(d,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
MODELS={"ce":"be7c36121e09c44f6cd1c68b24ff15ecb41b6acfb9a60eefda358b0968bc6bf7","first":"a63326b07758ee4bdca6944e10ce0776908c3dd1d5d9ba06a721ae8d89eb3e11"}
JOURNALS={"ce":"05b4136a698ac575c29ddeac31821928c8473f437fdfa1cdf1f07409e12d9bd8","first":"75ec6bef4fe14206ed02c1842d86785863387163b141547a3ae60a04c7d8ea8e"}
def raw(root,r,prompt,model):
 assert r["model_sha256"]==model
 f=root/r["request_directory"]
 for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):assert sha(f/n)==r[k]
 a=read(f/"request.json");b=read(f/"response.json")
 assert a["prompt"]==prompt and a["temperature"]==0 and a["top_k"]==1 and b["tokens"]==r["raw_tokens"] and b["content"].strip()==r["text"].strip()
 return a,b
def prepare():
 c=D/"i26-loop-context-v1";p=read(c/"plan.json","a8b66f9a8144300751f2269a84e5a589868894e324026cfd5f1145f71ac53ef5")
 q=read(c/"result.json","50d414876eb3a6981f113a7ccb97cf6a90d0b8e2ae6b45746084e2d8c3e05fd7")
 source=read(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")
 by={x["id"]:x for x in source["rows"]};rr={x["id"]:x for x in q["rows"]}
 rows=[];meta=[]
 for x in p["rows"]:
  if x["phase"]!="ce_first_divergence":continue
  id=x["source_id"];n=x["generated_prefix_length"];row=by[id];z={}
  for arm,h in MODELS.items():
   assert rr[x["id"]]["arms"][arm]["actual_greedy_match"] is True
   root=R/"r32-i25-first-native200-v1"/arm;j=root/"runs.jsonl";assert sha(j)==JOURNALS[arm]
   r=next(r for r in map(json.loads,j.read_text().splitlines()) if r["id"]==id and not r["repeat"])
   a,b=raw(root,r,row["prompt_ids"],h);ids=b["tokens"]
   assert row["prompt_ids"]+ids[:n]==x["prompt"] and ids[n]==x["expected_greedy"][arm]
   z[arm]=dict(token=ids[n],suffix=ids[n:],finish=r["finish"],request=a,response_sha256=r["response_sha256"])
  assert z["ce"]["request"]==z["first"]["request"] and z["ce"]["token"]!=z["first"]["token"]
  assert z["ce"]["finish"]=="eos" and z["first"]["finish"]=="length"
  for route in ("natural","force_ce","force_first"):
   forced=[] if route=="natural" else [z[route[6:]]["token"]]
   rows.append(dict(id=id+":"+route,direction=row["direction"],source=row["source"],prompt_ids=x["prompt"]+forced,reference="",route=route,source_id=id))
  meta.append(dict(id=id,n=n,expected=z))
 assert len(rows)==6 and len(meta)==2 and len({tuple(x["prompt_ids"]) for x in rows})==6
 O.mkdir(mode=0o700)
 dump(O/"panel.json",dict(status="I26B_BRANCH_DIAGNOSTIC_ONLY",rows=rows))
 dump(O/"expectations.json",dict(rows=meta,panel_sha256=sha(O/"panel.json"),limits="Two exposed native200 failure sources, no training or new quality estimate; forced prefix prefill may differ numerically from historical incremental decoding. Natural continuations and self-branch controls required before interpreting branch swap."))
 print("I26B_PREPARED",sha(O/"panel.json"),sha(O/"expectations.json"),flush=True)
def repeat(ids):
 best=None
 for j in range(len(ids)):
  for k in range(1,min(32,(len(ids)-j)//4)+1):
   b=ids[j:j+k]
   if b*4!=ids[j:j+4*k]:continue
   n=4
   while j+(n+1)*k<=len(ids) and ids[j+n*k:j+(n+1)*k]==b:n+=1
   if best is None or n*k>best["covered"]:best=dict(start=j,period=k,copies=n,covered=n*k)
 return best
def analyze():
 p=read(O/"panel.json","e09d44225ed6fd384e6cd419cfda794908e1a18384fb7bd5024a6c3853ced75d");e=read(O/"expectations.json","2933f61bafab04aa26e94aed5a6d46437c94f32460a9159edebee02f761e6b95");assert e["panel_sha256"]==sha(O/"panel.json")
 c=read(U/"complete.json");assert c["result_sha256"]=="d9835c30c2c16512907a607e582158464f98e1e23a00efe82fc6a97ba67309af";r=read(U/"result.json",c["result_sha256"]);assert c["requests"]==14 and r["rows"]==6
 by={x["id"]:x for x in p["rows"]};raws={};arms={}
 for arm,h in MODELS.items():
  root=U/arm;j=root/"runs.jsonl";assert sha(j)==r["metrics"][arm]["journal_sha256"]
  records=list(map(json.loads,j.read_text().splitlines()));assert len(records)==7
  seen={}
  for x in records:
   y=by[x["id"]];a,b=raw(root,x,y["prompt_ids"],h)
   for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):raws[str((root/x["request_directory"]/n).relative_to(R))]=x[k]
   if x["repeat"]:assert seen[x["id"]]["ids"]==b["tokens"] and seen[x["id"]]["text"]==b["content"];continue
   seen[x["id"]]=dict(ids=b["tokens"],text=b["content"],journal_text=x["text"],edge_whitespace_normalized=b["content"]!=x["text"],finish=x["finish"],response_sha256=x["response_sha256"])
  assert len(seen)==6;arms[arm]=seen
 out=[]
 for meta in e["rows"]:
  id=meta["id"];aa={}
  for arm in MODELS:
   routes={}
   for route in ("natural","force_ce","force_first"):
    a=arms[arm][id+":"+route];forced=[] if route=="natural" else [meta["expected"][route[6:]]["token"]]
    ids=forced+a["ids"];exp=meta["expected"][arm]["suffix"]
    n=0
    while n<min(len(ids),len(exp)) and ids[n]==exp[n]:n+=1
    same=(n==len(exp) if meta["expected"][arm]["finish"]=="length" else ids==exp and a["finish"]=="eos")
    routes[route]=dict(**a,forced_ids=forced,full_suffix_ids=ids,repeat=repeat(ids),historical_suffix_prefix_match=same,shared_historical_tokens=n)
   selfroute="force_"+arm
   aa[arm]=dict(routes=routes,control_exact=routes["natural"]["historical_suffix_prefix_match"] and routes[selfroute]["historical_suffix_prefix_match"])
  out.append(dict(id=id,arms=aa,all_controls_exact=all(v["control_exact"] for v in aa.values())))
 assert len(raws)==42
 dump(O/"result-v2.json",dict(status="I26B_ACTUAL_BRANCH_SWAP_DIAGNOSTIC",rows=out,raw_files=raws,eval_result_sha256=c["result_sha256"],limits="One forced token, not weight update. Interpret branch effect only where natural and self-branch replay match historical suffix (length case prefix only). EOS does not imply semantic correctness. No native training or promotion."))
 print("I26B_RESULT",sha(O/"result-v2.json"),flush=True)
if __name__=="__main__":
 assert len(sys.argv)==2
 {"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
