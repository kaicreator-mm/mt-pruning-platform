"""I26 diagnostic-only replay of loop entry and recurrence; never a training panel."""
import json,hashlib,sys,importlib.util
from pathlib import Path
D=Path.home()/".cache/mt-pruning/r32-capability-recovery-v2";R=D.parent
CORE=D/"i24-span.py"
assert hashlib.sha256(CORE.read_bytes()).hexdigest()=="dba5bf80c788ccb8c3fdb6f2a922da5e0e234b681cd9fb542d8d2b85cc5165b0"
spec=importlib.util.spec_from_file_location("core",CORE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
sha=m.sha
ARMS={"fusion":("r32-anchor-fusion-native200-v1","fusion","a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170","26a3443dca0ef8296d624836f24f59c2630a3c6755945f8d6bd2454259709ba2"),"ce":("r32-i25-first-native200-v1","ce","be7c36121e09c44f6cd1c68b24ff15ecb41b6acfb9a60eefda358b0968bc6bf7","05b4136a698ac575c29ddeac31821928c8473f437fdfa1cdf1f07409e12d9bd8"),"first":("r32-i25-first-native200-v1","first","a63326b07758ee4bdca6944e10ce0776908c3dd1d5d9ba06a721ae8d89eb3e11","75ec6bef4fe14206ed02c1842d86785863387163b141547a3ae60a04c7d8ea8e")}
def prepare(o):
 panel=R/"r31-k64-small-v1/flores-zhmy200.json";assert sha(panel)=="2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63"
 by={r["id"]:r for r in json.loads(panel.read_text())["rows"]};cases={"direct-dev:zh-my:298":(240,18),"direct-dev:zh-my:866":(60,8)}
 rows=[];pins={}
 for id,(start,period) in cases.items():
  tokens={};requests={};meta={}
  for arm,(root,name,model,jsha) in ARMS.items():
   j=R/root/name/"runs.jsonl";assert sha(j)==jsha
   r=next(r for r in map(json.loads,j.read_text().splitlines()) if r["id"]==id and not r["repeat"])
   assert r["model_sha256"]==model and r["finish"]==("length" if arm=="first" else "eos")
   f=j.parent/r["request_directory"]
   for n,k in (("request.json","request_sha256"),("response.json","response_sha256"),("server.log","server_log_sha256")):assert sha(f/n)==r[k]
   a=json.loads((f/"request.json").read_text());b=json.loads((f/"response.json").read_text());assert a["prompt"]==by[id]["prompt_ids"] and b["tokens"]==r["raw_tokens"] and a["temperature"]==0 and a["top_k"]==1
   tokens[arm]=b["tokens"];requests[arm]=a;meta[arm]={k:r[k] for k in ("request_sha256","response_sha256","server_log_sha256")}
  assert requests["fusion"]==requests["ce"]==requests["first"]
  pins[id]=meta
  f=tokens["first"];assert f[start:start+period]*4==f[start:start+period*4]
  # Exact first differing token between CE and first (not necessarily the onset of failure).
  n=0
  while n<min(len(tokens["ce"]),len(f)) and tokens["ce"][n]==f[n]:n+=1
  assert n<min(len(tokens["ce"]),len(f))
  # Probe actual first-vs-CE divergence, then the actual recurrent prefix after one and two complete copies.
  for label,pos in (("ce_first_divergence",n),("repeat_after_one",start+period),("repeat_after_two",start+2*period)):
   pref=f[:pos];p=requests["first"]["prompt"]+pref;expected={}
   for arm,z in tokens.items():
    if len(z)>pos and z[:pos]==pref:expected[arm]=z[pos]
   assert expected["first"]==f[pos] and len(p)+1<=512
   # One forced token is enough for the complete next-token logits; score original first-arm token.
   rows.append(dict(id=id+":"+label,source_id=id,phase=label,generated_prefix_length=pos,prompt=p,forced=[f[pos]],expected_greedy=expected,ce_counterfactual=tokens["ce"][pos] if label=="ce_first_divergence" else None,training_eligible=False))
 assert len(rows)==6 and len({tuple(x["prompt"]) for x in rows})==6
 o.mkdir(mode=0o700)
 inp=o/"inputs.txt";inp.write_text(str(len(rows))+"\n"+"".join(f"{len(q['prompt'])} 1\n"+" ".join(map(str,q["prompt"]+q["forced"]))+"\n" for q in rows))
 (o/"plan.json").write_text(json.dumps(dict(status="I26_DIAGNOSTIC_ONLY",rows=rows,source_pins=pins,models=ARMS,inputs_sha256=sha(inp)),sort_keys=True))
 print("I26_PREPARED",sha(o/"plan.json"),flush=True)
def analyze(o):
 p=json.loads((o/"plan.json").read_text());assert sha(o/"inputs.txt")==p["inputs_sha256"] and len(p["rows"])==6
 files={};rows=[]
 import struct,numpy as np
 for arm in ARMS:assert {f.name for f in (o/arm).glob("*.bin")}=={f"{i}-0.bin" for i in range(6)}
 for i,q in enumerate(p["rows"]):
  arms={}
  for arm in ARMS:
   f=o/arm/f"{i}-0.bin";files[str(f.relative_to(o))]=sha(f);a=m.score(f,q,64)
   n=len(q["prompt"]);pos=0
   with f.open("rb") as h:
    h.read(24)
    while pos<n:
     c=min(32,n-pos);assert h.read(12)==struct.pack("<3i",pos,c,0);pos+=c;z=np.frombuffer(h.read(m.V*4),dtype="<f4").astype(np.float64)
   assert int(z.argmax())==a["first_argmax"]
   target=q["forced"][0];alt=q["ce_counterfactual"];expected=q["expected_greedy"].get(arm)
   a.update(actual_greedy_expected=expected,actual_greedy_match=(a["first_argmax"]==expected if expected is not None else None),repeat_token_margin=float(z[target]-z[alt]) if alt is not None else None,top1_minus_repeat=float(z.max()-z[target]))
   arms[arm]=a
  rows.append(dict(id=q["id"],phase=q["phase"],source_id=q["source_id"],generated_prefix_length=q["generated_prefix_length"],arms=arms))
 assert len(files)==18
 with (o/"result.json").open("x") as f:json.dump(dict(status="I26_ACTUAL_LOOP_CONTEXT_DIAGNOSTIC",rows=rows,files=files,plan_sha256=sha(o/"plan.json"),limits="Native research diagnostics only. No model mutation, no training. Capture argmax mismatch invalidates witnessed decision attribution. A repeated next token does not prove an entire loop."),f,sort_keys=True,allow_nan=False)
 print("I26_RESULT",sha(o/"result.json"),flush=True)
if __name__=="__main__":
 assert len(sys.argv)==3
 {"prepare":prepare,"analyze":analyze}[sys.argv[1]](Path(sys.argv[2]))
