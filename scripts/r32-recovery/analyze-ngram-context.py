"""Matched source-retrieved vs unrelated-context vs original fusion, no repeat baseline."""
import pathlib as P,json,hashlib,collections as C
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"ngram-context-v1";H=D/"anchor-fusion-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
s=rd(O/"selection.json","88cc8715b1c035e4865783df9040af2565a3cd94ef6deaf725ce102547352864");ids={r["id"] for r in s["rows"]};assert len(ids)==17
panels={a:rd(O/(a+".json"),h) for a,h in (("retrieved","66e75c6a1394e2d2d7aa5b8c27fa6a1a409ecab7fc3e2aa4323a984e05e2e479"),("control","427ea20efaa93d8133dc28e17695014358500652f3514c5c494b9f6e81f94545"))}
p=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")
orig={r["id"]:r for r in p["rows"]};arms={};scores={};refs={}
for a in ("original","retrieved","control"):
 if a=="original":
  root=R/"r32-anchor-fusion-native200-v1";name="fusion";jsha="26a3443dca0ef8296d624836f24f59c2630a3c6755945f8d6bd2454259709ba2";rsha="4d811e9d39d701db5ecb786b6ac545a398ae12459262f255a110eba10086ef74";n=202;rows=orig
 else:
  root=R/f"r32-ngram-context-{a}-v1";name="fusion";done=rd(root/"complete.json");rsha=done["result_sha256"];n=19;assert done["requests"]==n
  rp=rd(root/"admission.json");assert rp["panel_sha256"]==sha(O/(a+".json"))
  rows={r["id"]:r for r in panels[a]["rows"]};assert set(rows)==ids
  for i,r in rows.items():
   assert all(r[k]==orig[i][k] for k in orig[i] if k!="prompt_ids")
  jsha=rd(root/name/"complete.json")["journal_sha256"]
 result=rd(root/"result.json",rsha);jp=root/name/"runs.jsonl";assert sha(jp)==jsha
 jj=[json.loads(x) for x in jp.read_text().splitlines()];assert len(jj)==n
 seen={}
 for r in jj:
  assert r["model_sha256"]=="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
  q=root/name/r["request_directory"]
  req=rd(q/"request.json",r["request_sha256"]);assert req["prompt"]==rows[r["id"]]["prompt_ids"]
  rd(q/"response.json",r["response_sha256"]);assert sha(q/"server.log")==r["server_log_sha256"]
  if r["repeat"]:assert r["raw_tokens"]==seen[r["id"]]["raw_tokens"]
  else:assert r["id"] not in seen;seen[r["id"]]=r
 arms[a]={i:seen[i] for i in ids};scores[a]={d:result["directions"][d][name]["sentence_scores"] for d in ("zh-my","my-zh")}
 refs[a]={"journal":jsha,"result":rsha}
summary={};out=[]
for d in ("zh-my","my-zh"):
 ii=sorted(i for i in ids if orig[i]["direction"]==d);assert ii
 y={a:np.array([scores[a][d][i] for i in ii]) for a in arms}
 rng=np.random.default_rng(127);ix=rng.integers(0,len(ii),(10000,len(ii)))
 summary[d]={"n":len(ii),"sentence_mean":{a:float(v.mean()) for a,v in y.items()},"comparisons":{}}
 for a,b in (("retrieved","original"),("control","original"),("retrieved","control")):
  v=y[a]-y[b];summary[d]["comparisons"][a+"-"+b]={"paired_mean":float(v.mean()),"ci95":np.quantile(v[ix].mean(1),[.025,.975]).tolist(),"win_tie_loss":[int((v>1e-9).sum()),int((abs(v)<=1e-9).sum()),int((v< -1e-9).sum())]}
 for i in ii:out.append(dict(id=i,direction=d,source=orig[i]["source"],reference=orig[i]["reference"],outputs={a:arms[a][i]["text"] for a in arms},finish={a:arms[a][i]["finish"] for a in arms},score={a:scores[a][d][i] for a in arms}))
print("RESULT",save(O/"result.json",dict(status="ACTUAL_SOURCE_CONTEXT_RETRIEVAL_PILOT",refs=refs,summary=summary,rows=out,limits="17 selected exposed source-similar native cases; exact same model with different prompts; unrelated example length approximately matched. No general quality claim, no expert conversion.")),json.dumps(summary),flush=True)
