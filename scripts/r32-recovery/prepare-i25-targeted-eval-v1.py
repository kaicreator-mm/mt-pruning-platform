"""I25 fixed targeted free-generation panel and verified historical Fusion baseline."""
import pathlib as P,json,hashlib,collections
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";W=D/"i25-matched-first-v1";O=W/"evaluation"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
def dump(p,v):
 with p.open("x") as f:json.dump(v,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
train=load(W/"train.json","1eebdae078842c9280834aa05e8f4a55f0b2d7d6f48fdc1ef898c832aef496f4")
new=load(D/"i25-source-screen-v1/panel.json","c0636200e680cf618cd13024cfc9b641065b61ee226853e64ee7573213a555d0")
old=load(D/"p0-risk-source-panel-v1/panel.json","ed17889ee94aa1738fcbdd208aa460957ff4cc7ab11d9ffda7c8b344f6788441")
oldpair=load(D/"p0-risk-source-panel-v1/paired-result.json","b7e4db85cfb6976bc3d30667b8815754f40a0089b4d3658ec841af5853394e51")
sets={"fit":{r["id"] for r in train["rows"]},"held_recovery":{"gemini-scale01-"+s for s in ("zh-my-000787","zh-my-001546","zh-my-001370","my-zh-001643")},"held_retention":{"gemini-scale01-"+s for s in ("zh-my-000131","zh-my-001378","zh-my-000756","my-zh-000753","my-zh-000021","my-zh-001547","my-zh-000291","my-zh-001634","my-zh-000029")}}
assert sum(map(len,sets.values()))==len(set.union(*sets.values()))==20
roots={"fit":R/"r32-i25-source-screen-v1/fusion","held_retention":R/"r32-i25-source-screen-v1/fusion","held_recovery":R/"r32-p0-risk-source-fusion-v1/fusion"}
rows=[];baseline=[];hashes={}
for split,ids in sets.items():
 root=roots[split];j=root/"runs.jsonl"
 if split!="held_recovery":assert sha(j)=="01c26501c7d30d80bffd31ee9ad0bd3f4e940c7392f3e02d4bd689cc8e58c5cd"
 hashes[str(j.relative_to(R))]=sha(j)
 br={r["id"]:r for r in map(json.loads,j.read_text().splitlines()) if not r["repeat"]}
 by={r["id"]:r for r in (old if split=="held_recovery" else new)["rows"]}
 for id in sorted(ids):
  p=by[id];r=br[id];w=root/r["request_directory"]
  assert r["model_sha256"]=="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
  for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):
   f=w/n;h=sha(f);assert h==r[k]
   if split=="held_recovery":assert oldpair["files"][str(f.relative_to(R))]==h
   hashes[str(f.relative_to(R))]=h
  req=json.loads((w/"request.json").read_text());resp=json.loads((w/"response.json").read_text())
  assert req["prompt"]==p["prompt_ids"] and resp["content"]==r["text"] and resp["tokens"]==r["raw_tokens"] and req["temperature"]==0 and req["top_k"]==1
  assert resp["stop_type"]=="eos" and not resp["truncated"]
  rows.append(dict(id=id,direction=p["direction"],source=p["source"],reference=p["reference"],prompt_ids=p["prompt_ids"],split=split))
  baseline.append(dict(id=id,direction=p["direction"],split=split,text=r["text"],raw_tokens=r["raw_tokens"],finish=r["finish"],response_sha256=r["response_sha256"]))
assert len(rows)==20 and len({r["source"] for r in rows})==20
O.mkdir(mode=0o700)
dump(O/"targeted-panel.json",dict(rows=rows,status="FROZEN_I25_TARGETED_RESEARCH_PANEL",limits="7 fit diagnostics, 4 historical I24 recovery sources held out of I25, 9 I25 retained local facts. Not independent gold or release test. Do not aggregate fit and held-out claims."))
dump(O/"targeted-fusion-baseline.json",dict(rows=baseline,files=hashes,panel_sha256=sha(O/"targeted-panel.json"),status="ACTUAL_HISTORICAL_FUSION_REUSE_VERIFIED"))
print("I25_TARGETED",sha(O/"targeted-panel.json"),sha(O/"targeted-fusion-baseline.json"),dict(collections.Counter(r["split"] for r in rows)),flush=True)
