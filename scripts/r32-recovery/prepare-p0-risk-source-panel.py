"""P0 source-risk panel for actual K64 failure attribution, not training admission.
Select by preexisting risk flags, never by current model error or native200 label.
Reuse all exact historical K128 requests/outputs; generate only new Fusion outputs.
"""
import pathlib as P,json,hashlib,collections as C,unicodedata as U,regex as re
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";F=R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen";O=D/"p0-risk-source-panel-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
hashes=["1b2829fd3f41f278c38a05deba213846a8bf5d5b5605b3e9dd6c06a27781c485","fe651ba5ddce78aecc822e1c8db44dfb902df1e73907ef841e309cc4f0cbe0d2","2a83d2939f28ff7893136b63edf20c6d6b609b5e4f86fe51a0788129702561b5","b74f7a17fcb9917e3a7bb9dbba0b6ae2596d79cf5e391b539cb03e153d3e9e7c","37e1f49abf1598f5ec30a149c4663f2c060a7ff3af2dd03e5311318596e6627b","46cd2f70b66159ea19e3cf2d38f252bdfa6cce24eeb97ff9952cdb223ed60b39","fd8e1347f70da56b6fa94de3eec79d3f566bdf119ac25eb262603fb606d52fc6","c0093c0398cbf7b51a76513b0892e6afb00498146e6838d21b5a68f18f8be28e","8d5e5a4c0362a871f6bee4b01cb47ad76bf3dc9a203db201db764da1279e8d42","fd473353ff47ac07400b6687d3d49b35f88333dbef9dfbd49d305d52d8d9ea04"]
teacher={}
for i,h in enumerate(hashes,1):
 p=R/f"r31-wave01-k128-b{i:02d}/K128_Q4/runs.jsonl";assert sha(p)==h
 for r in map(json.loads,p.read_text().splitlines()):
  if r["repeat"]:continue
  assert r["id"] not in teacher and r["model_sha256"]=="5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"
  teacher[r["id"]]=(p.parent,r)
assert len(teacher)==4000
tp=F/"train-lineage.jsonl";dp=F/"dev-lineage.jsonl";assert sha(tp)=="81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018" and sha(dp)=="d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0"
train=list(map(json.loads,tp.read_text().splitlines()));dev=list(map(json.loads,dp.read_text().splitlines()));assert len(train)==2000 and len(dev)==400
prior=[]
for folder,h in (("ngram-fusion-structure-v1","f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87"),("ngram-shadow-direction-decode-v1","80a1804ccaa18959044a94a98914b89923663c45b04a98c661dba35359f61df7"),("ngram-fact-numeric-holdout-v1","83556fe9508f4b8fa52ca75b69f4d5954eb1756f35d2aab8dce577875c368672")):
 prior+=rd(D/folder/"plan.json",h)["rows"]
prior+=rd(D/"ngram-student-rollout-v1/result.json","ae34947ee8c677dffc864c017225ab81047c7d69502e30855b63265d9a44fe09")["rows"]
groups={r["group"] for r in prior};assert len(groups)==237
norm=lambda s:re.sub(r"[\p{Z}\p{P}\p{C}]","",U.normalize("NFKC",s)).casefold()
native=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")["rows"]
excluded={norm(r["source"]) for r in dev+native+[r for r in prior if "source" in r]}
# 12 per direction, balanced risk categories and one low-risk control stratum.
# Use the source-only risk labels already stored in the frozen lineage; categories may overlap.
rows=[];coverage={}
for d in ("zh-my","my-zh"):
 a=[r for r in train if r["direction"]==d and r["article"] not in groups and norm(r["source"]) not in excluded and 1<=r["response_start"]<=512 and r["id"] in teacher]
 used=set()
 for kind in ("term_entity_domain","quantity_identifier","logic","control"):
  b=[r for r in a if r["article"] not in used and ((not r["review_evidence"].get("risk")) if kind=="control" else kind in r["review_evidence"].get("risk",[]))]
  coverage[d+"/"+kind]=len(b);assert len(b)>=3
  b=sorted(b,key=lambda r:(r["response_start"],hashlib.sha256(("p0risk:"+kind+":"+r["id"]).encode()).hexdigest()))
  for i in range(3):
   r=b[(2*i+1)*len(b)//6];used.add(r["article"]);q,t=teacher[r["id"]];w=q/t["request_directory"]
   assert t["direction"]==d
   for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):assert sha(w/n)==t[k]
   req=json.loads((w/"request.json").read_text());resp=json.loads((w/"response.json").read_text());assert req["prompt"]==r["input_ids"][:r["response_start"]] and resp["content"]==t["text"] and resp["tokens"]==t["raw_tokens"]
   assert hashlib.sha256(r["source"].encode()).hexdigest()==r["source_sha256"]
   rows.append(dict(id=r["id"],direction=d,group=r["article"],source=r["source"],reference=r["target"],prompt_ids=req["prompt"],split="train_diagnostic",domain=r["domain"],risk_stratum=kind,teacher_selected=r["teacher"],teacher_k128=t["text"],teacher_k128_finish=t["finish"],teacher_request_sha256=t["request_sha256"],teacher_response_sha256=t["response_sha256"],teacher_server_log_sha256=t["server_log_sha256"],teacher_request_directory=str(w.relative_to(R))))
assert len(rows)==24 and len({r["group"] for r in rows})==24 and len({r["id"] for r in rows})==24
O.mkdir(mode=0o700)
p=O/"panel.json"
with p.open("x") as f:json.dump(dict(rows=rows,scope="P0 source-risk train diagnostics",coverage=coverage,limits="Source-risk stratified 24 training-split diagnostics, three per direction/stratum, not independent qualification. Existing K128 actual request/response/log pinned. No new labels, no training, no error-conditioned selection. Reference is historical screened multi-teacher target not human gold. Native200 not used as training label."),f,ensure_ascii=False,sort_keys=True,indent=2)
print("PANEL",sha(p),json.dumps(coverage),flush=True)
for r in rows:print(r["id"],r["direction"],r["risk_stratum"],r["teacher_selected"],len(r["prompt_ids"]))
