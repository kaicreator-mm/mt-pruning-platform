"""Derive a bounded plan only from already exposed R26 main rows."""
import pathlib,hashlib,json
P=pathlib.Path;R=P.home()/".cache/mt-pruning";D=R/"r26-native-panel-v1"
def sha(b):return hashlib.sha256(b).hexdigest()
def need(v,m):
 if not v:raise ValueError(m)
p=(D/"panel.json").read_bytes();need(sha(p)=="7db3f8a5785e89c2c487fda774915aa2496191290e1ee0ab24ea8f64f59d091f","panel")
rows=json.loads(p)["rows"];need(len(rows)==62 and all(r["id"].startswith("calibration:") for r in rows),"panel scope")
a=(D/"native-evidence-v1-manifest.json").read_bytes();need(sha(a)=="ad12acbbb8799c3d3a7f9fbf7f5dfbb70e30b90298b0702576fc44e29246f5e7","archive")
b=(D/"128/runs.jsonl").read_bytes();need(sha(b)==json.loads(a)["files"]["128/runs.jsonl"],"teacher journal")
j={r["id"]:r for r in map(json.loads,b.splitlines()) if not r["repeat"]}
need(set(j)=={r["id"] for r in rows},"teacher coverage")
# The final native raw token can be EOS. Require at least nine tokens, never include final token.
# Actual vocab EOG check still required in the reviewed runner.
out=[]
for d in ("zh-my","my-zh","zh-en","en-zh","en-my","my-en"):
 eligible=[r for r in rows if r["direction"]==d and 1<=len(r["prompt_ids"])<=512 and len(j[r["id"]]["raw_tokens"])>=9]
 need(eligible,"insufficient direction "+d);r=min(eligible,key=lambda r:r["id"]);t=j[r["id"]]["raw_tokens"][:8]
 need(all(type(x)==int and x>=0 for x in r["prompt_ids"]+t),"token type")
 out.append(dict(id=r["id"],direction=d,prompt_tokens=len(r["prompt_ids"]),prompt_sha256=sha(json.dumps(r["prompt_ids"],separators=(",",":")).encode()),forced_tokens=8,forced_sha256=sha(json.dumps(t,separators=(",",":")).encode())))
print(json.dumps(dict(status="PROPOSED_DIAGNOSTIC_FREEZE_NO_RUN",panel_sha256=sha(p),teacher_journal_sha256=sha(b),rows=out,paths=["full128","masked128","compact96"],observer_modes=[False,True],trajectory_budget=36,prefill_chunk=64,forced_tokens=8,placement="CPU-only mmap initial same-backend proposal; actual V100 CUDA later separate reviewed task",limits="No new data or model inference. Exact EOG, actual header and full artifact digests, independent trusted admission, complete output manifests, process-group timeout and per-path observer controls still required. No-op byte artifact and actual forward comparison require separate run. If any selected prompt fails, stop, no reselection."),sort_keys=True,indent=2))
