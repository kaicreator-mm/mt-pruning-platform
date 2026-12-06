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
V1=O;O=D/"i47-l41-transfer-v2"
def prepare():
 p=rd(V1/"plan.json","cea5d4f1225789e3b01aa614472cb863da63c5280e42638d6293c371038656e8")
 assert sha(V1/"vectors.bin")==p["vectors_sha256"] and sha(V1/"inputs.txt")==p["inputs_sha256"]
 rows=p["rows"][2:];assert len(rows)==4
 O.mkdir(mode=0o700)
 b=(V1/"vectors.bin").read_bytes();assert struct.unpack_from("<4i",b)==(0x49343731,41,6,2048)
 with (O/"archived.bin").open("xb") as f:f.write(struct.pack("<4i",0x49343731,41,4,2048)+b[16+2*2*2048*4:])
 with (O/"inputs.txt").open("x") as f:
  f.write("4\n")
  for q in rows:
   ids=q["prompt"]+q["forced"][:-1];assert len(ids)==q["decision_pos"]
   f.write(f'{len(q["prompt"])} {len(ids)} {q["correct"]} {q["contrast"]}\n'+" ".join(map(str,ids))+"\n")
 print("PREPARE",put(O/"prepare.json",dict(rows=rows,prior_plan_sha256=sha(V1/"plan.json"),archived_sha256=sha(O/"archived.bin"),inputs_sha256=sha(O/"inputs.txt"))),flush=True)
def qualify():
 p=rd(O/"prepare.json");v=rd(V1/"plan.json",p["prior_plan_sha256"]);g=v["gates"]
 assert sha(O/"inputs.txt")==p["inputs_sha256"] and sha(O/"archived.bin")==p["archived_sha256"]
 original=D/"i43-semantic-span-source-v1";h=rd(original/"result.json","a5091b0bc216dc007f2e1202f0b3a7572e5c7c53b50dd42e9e498a6432face91")
 states=[];files={};checks=[]
 for i,q in enumerate(p["rows"]):
  rec=[];logits=[]
  for mode in (0,1):
   f=O/"capture"/f"{i}-{mode}.json";b=f.with_suffix(".bin")
   for z in (f,b):files[str(z.relative_to(O))]=sha(z)
   r=rd(f);x=np.fromfile(b,dtype="<f4").astype(np.float64);assert len(x)==120832 and np.isfinite(x).all() and r["mode"]==mode and r["patches"]==0 and r["argmax"]==int(x.argmax()) and abs(r["margin"]-(x[q["correct"]]-x[q["contrast"]]))<1e-6
   rec.append(r);logits.append(x)
  key=f'fusion/{q["old_row"]}-0.bin';f=original/key;assert sha(f)==h["files"][key]
  hist,_=m.state(f,len(q["prompt"]),len(q["prompt"])+q["old_forced_count"],64,0,q["decision_pos"])
  k=m.kl(hist,logits[0]);obs=m.kl(logits[0],logits[1]);a,b=rec
  assert k<=g["historical_kl"] and obs<=g["observer_kl"] and a["argmax"]==b["argmax"]==int(hist.argmax()) and abs(a["margin"]-b["margin"])<=g["observer_margin"]
  f=O/"capture"/f"{i}-1.state.bin";files[str(f.relative_to(O))]=sha(f);z=np.fromfile(f,dtype="<f4");assert z.shape==(2048,) and np.isfinite(z).all();states.append(z)
  checks.append(dict(id=q["id"],variant=q["variant"],historical_kl=k,observer_kl=obs,archived_state_relative=b["state_rel"]))
 assert len(files)==20 and len(states)==4
 with (O/"vectors.bin").open("xb") as f:
  f.write(struct.pack("<4i",0x49343731,41,4,2048))
  for i,a in enumerate(states):
   b=states[i^1];assert p["rows"][i]["id"]==p["rows"][i^1]["id"] and np.linalg.norm(b-a)/np.linalg.norm(a)<=2
   f.write(a.tobytes());f.write(b.tobytes())
 print("QUALIFIED",put(O/"qualification.json",dict(prepare_sha256=sha(O/"prepare.json"),files=files,checks=checks,vectors_sha256=sha(O/"vectors.bin"))),json.dumps(checks),flush=True)
def analyze():
 p=rd(V1/"plan.json","cea5d4f1225789e3b01aa614472cb863da63c5280e42638d6293c371038656e8");prep=rd(O/"prepare.json");qual=rd(O/"qualification.json");assert qual["prepare_sha256"]==sha(O/"prepare.json") and prep["prior_plan_sha256"]==sha(V1/"plan.json") and sha(O/"inputs.txt")==prep["inputs_sha256"] and sha(O/"vectors.bin")==qual["vectors_sha256"];assert all(sha(O/k)==h for k,h in qual["files"].items())
 old=rd(I/"result.json",p["source_sha256"]);original=D/"i43-semantic-span-source-v1";h=rd(original/"result.json","a5091b0bc216dc007f2e1202f0b3a7572e5c7c53b50dd42e9e498a6432face91")
 files={};rows=[];g=p["gates"]
 for i,q in enumerate(p["rows"]):
  rec=[];logits=[]
  for mode in range(4):
   f=V1/"raw"/f"{i}-{mode}.json" if i<2 else O/("capture" if mode<2 else "transfer")/f"{i-2}-{mode}.json";b=f.with_suffix(".bin")
   for z in (f,b):files[str(z.relative_to(D))]=sha(z)
   r=rd(f);x=np.fromfile(b,dtype="<f4").astype(np.float64);assert len(x)==120832 and np.isfinite(x).all()
   assert r["mode"]==mode and r["patches"]==int(mode>=2) and abs(r["margin"]-(x[q["correct"]]-x[q["contrast"]]))<1e-6 and r["argmax"]==int(x.argmax())
   if mode and (i<2 or mode>=2):assert r["state_rel"]<=g["state_relative"]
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
 out=dict(status="ACTUAL_I47_RECIPROCAL_TRANSFER_V2_COMBINED",plan_sha256=sha(V1/"plan.json"),qualification_sha256=sha(O/"qualification.json"),files=files,rows=rows,witness_gate=all(x["witness"] for x in rows),mechanism_gate=all(x["gate"] for x in rows),limits=p["limits"])
 print("RESULT",put(O/"result.json",out),json.dumps(rows),flush=True)
if __name__=="__main__":{"prepare":prepare,"qualify":qualify,"analyze":analyze}[sys.argv[1]]()
