"""I47 fixed L41 reciprocal within-Fusion transfer, no weight changes."""
import pathlib as P,sys,struct,json,hashlib,importlib.util
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i45-semantic-propagation-v1";O=D/"i47-l41-transfer-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_bytes())
def put(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,allow_nan=False)
 return sha(p)
f=D/"i45-semantic-propagation-analyze-v1.py";assert sha(f)=="232ad522dc6e46a362f411ec9c5d3bcd5fd9da499d49200786d559fdd82dc7f5"
sp=importlib.util.spec_from_file_location("capture",f);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
def prepare():
 p=rd(I/"plan.json","3d79fd7900ce8015174a8ceed2cacf8dd6ed0ee1e81c9971b8455b66c2bd4e63")
 r=rd(I/"result.json","df6e1291e4d1ef694bf64fb8a2a95e05fafe8d9935d98d16b06f96d226a3604e")
 a=rd(D/"i46-directional-accounting-v1/result.json","fa5dd3cdccd7d3ab979ba60868f8a0d8bf25b034f28bf04b44b20f318d58efff");assert a["source_sha256"]==sha(I/"result.json")
 valid={x["id"] for x in a["rows"] if x["arm"]=="fusion" and x["readout_valid"]};assert len(valid)==3
 states=[];rows=[];files={}
 for i,q in enumerate(p["witnesses"]):
  if q["id"] not in valid:continue
  assert r["rows"][i]["controls"]["fusion"]["valid"]
  n=len(q["prompt"]);k=len(q["forced"]);assert q["decision_pos"]==n+k-1 and k>=2
  f=I/"fusion"/f"{i}-1.bin";key=str(f.relative_to(I));assert sha(f)==r["files"][key];files[key]=sha(f)
  z,t=m.state(f,n,n+k,64,1,q["decision_pos"]);v=t["l_out-41"];assert v.shape==(2048,) and np.isfinite(v).all()
  states.append(v.astype("<f4"));rows.append(dict(**q,capture_index=i,on_margin=float(z[q["correct"]]-z[q["contrast"]])))
 assert len(rows)==6
 O.mkdir(mode=0o700)
 with (O/"vectors.bin").open("xb") as f:
  f.write(struct.pack("<4i",0x49343731,41,6,2048))
  for i,q in enumerate(rows):
   donor=i^1;assert rows[donor]["id"]==q["id"] and rows[donor]["variant"]!=q["variant"]
   a,b=states[i],states[donor];q["donor_index"]=donor;q["archived_relative_delta"]=float(np.linalg.norm(b-a)/np.linalg.norm(a));assert q["archived_relative_delta"]<=2
   f.write(a.tobytes());f.write(b.tobytes())
 with (O/"inputs.txt").open("x") as f:
  f.write("6\n")
  for q in rows:
   # Exclude the token being scored. Preserve original prefill schedule.
   ids=q["prompt"]+q["forced"][:-1];assert len(ids)==q["decision_pos"]
   f.write(f'{len(q["prompt"])} {len(ids)} {q["correct"]} {q["contrast"]}\n'+" ".join(map(str,ids))+"\n")
 out=dict(status="I47_FROZEN_RECIPROCAL_L41_PLAN",rows=rows,files=files,source_sha256=sha(I/"result.json"),vectors_sha256=sha(O/"vectors.bin"),inputs_sha256=sha(O/"inputs.txt"),gates=dict(historical_kl=.0001,observer_kl=.01,observer_margin=.25,self_kl=.0001,self_margin=.05,state_relative=.03,target_gain=.5,control_drop=.25),limits="One fixed L41 output, chosen after I46, six exposed states. Donor source differs in length/positions and earlier KV state; only last position transferred. Not a deployable method, not expert-specific, not full semantic or free-generation recovery. Require reciprocal margin directions and retained-control safety.")
 print("PLAN",put(O/"plan.json",out),json.dumps([(q["id"],q["variant"],q["archived_relative_delta"]) for q in rows]),flush=True)
def analyze():
 p=rd(O/"plan.json");assert sha(O/"inputs.txt")==p["inputs_sha256"] and sha(O/"vectors.bin")==p["vectors_sha256"]
 old=rd(I/"result.json",p["source_sha256"]);original=D/"i43-semantic-span-source-v1";h=rd(original/"result.json","a5091b0bc216dc007f2e1202f0b3a7572e5c7c53b50dd42e9e498a6432face91")
 files={};rows=[];g=p["gates"]
 for i,q in enumerate(p["rows"]):
  rec=[];logits=[]
  for mode in range(4):
   f=O/"raw"/f"{i}-{mode}.json";b=f.with_suffix(".bin")
   for z in (f,b):files[str(z.relative_to(O))]=sha(z)
   r=rd(f);x=np.fromfile(b,dtype="<f4").astype(np.float64);assert len(x)==120832 and np.isfinite(x).all()
   assert r["mode"]==mode and r["patches"]==int(mode>=2) and abs(r["margin"]-(x[q["correct"]]-x[q["contrast"]]))<1e-6 and r["argmax"]==int(x.argmax())
   if mode:assert r["state_rel"]<=g["state_relative"]
   if mode>=2:assert r["target_rel"]<=1e-6 and r["delta_rel"]<=2
   rec.append(r);logits.append(x)
  key=f'fusion/{q["old_row"]}-0.bin';f=original/key;assert sha(f)==h["files"][key]
  x,_=m.state(f,len(q["prompt"]),len(q["prompt"])+q["old_forced_count"],64,0,q["decision_pos"])
  hist=m.kl(x,logits[0]);obs=m.kl(logits[0],logits[1]);selfk=m.kl(logits[1],logits[2])
  a,b,c,d=rec
  witness=hist<=g["historical_kl"] and obs<=g["observer_kl"] and selfk<=g["self_kl"] and a["argmax"]==b["argmax"]==c["argmax"]==int(x.argmax()) and abs(a["margin"]-b["margin"])<=g["observer_margin"] and abs(b["margin"]-c["margin"])<=g["self_margin"] and c["delta_rel"]==0
  delta=d["margin"]-c["margin"];target=q["role"]=="recovery"
  expected_direction=1 if q["variant"]=="context" else -1
  gate=expected_direction*delta>=g["target_gain"] if target else d["margin"]>0 and delta>=-g["control_drop"] and d["argmax"]==c["argmax"]
  rows.append(dict(id=q["id"],variant=q["variant"],role=q["role"],witness=bool(witness),gate=bool(gate),delta=delta,margin_before=c["margin"],margin_after=d["margin"],argmax_changed=d["argmax"]!=c["argmax"],historical_kl=hist,observer_kl=obs,self_kl=selfk,modes=rec))
 assert len(files)==48 and len(rows)==6
 out=dict(status="ACTUAL_I47_RECIPROCAL_TRANSFER",plan_sha256=sha(O/"plan.json"),files=files,rows=rows,witness_gate=all(x["witness"] for x in rows),mechanism_gate=all(x["gate"] for x in rows),limits=p["limits"])
 print("RESULT",put(O/"result.json",out),json.dumps(rows),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
