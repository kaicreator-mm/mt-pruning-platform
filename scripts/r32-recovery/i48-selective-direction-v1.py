"""I48 one fixed cross-source rank-one projection vs equal-norm complement.
Oracle uses paired source differences, not deployable detection or correction.
The held source never defines its direction; both recovery sources are exposed.
"""
import pathlib as P,sys,struct,json,hashlib,importlib.util
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";V=D/"i47-l41-transfer-v1";W=D/"i47-l41-transfer-v2";O=D/"i48-selective-direction-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_bytes())
def put(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,allow_nan=False)
 return sha(p)
def split(delta,direction):
 direction=np.asarray(direction,dtype=np.float64);delta=np.asarray(delta,dtype=np.float64)
 assert np.isfinite(delta).all() and np.isfinite(direction).all() and np.linalg.norm(direction)>0
 u=direction/np.linalg.norm(direction);p=u*np.dot(delta,u);r=delta-p
 assert np.linalg.norm(r)>0
 c=r*np.linalg.norm(p)/np.linalg.norm(r)
 assert abs(np.dot(p,c))<=1e-8 and np.isclose(np.linalg.norm(p),np.linalg.norm(c))
 return p,c
def vectors(p,h,n):
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h and struct.unpack_from("<4i",b)==(0x49343731,41,n,2048)
 a=np.frombuffer(b,dtype="<f4",offset=16).astype(np.float64).reshape(n,2,2048)
 assert np.array_equal(a[:,1],a[np.arange(n)^1,0]);return a[:,0]
def prepare():
 p=rd(V/"plan.json","cea5d4f1225789e3b01aa614472cb863da63c5280e42638d6293c371038656e8")
 r=rd(W/"result.json","4cddc6867dd6717a66c36277c3e90ef19a19b49d06680e8ca5f04ab5a618f540")
 q=rd(W/"qualification.json","d5c227fadc9c77f3a4e294e18dd3f9fe68dce7a6914fb55811a13633c483ca98")
 assert r["witness_gate"] and not r["mechanism_gate"] and len(r["files"])==48 and all(sha(D/k)==v for k,v in r["files"].items())
 assert len(q["files"])==20 and all(sha(W/k)==v for k,v in q["files"].items())
 assert sha(V/"inputs.txt")==p["inputs_sha256"]
 x=np.concatenate([vectors(V/"vectors.bin",p["vectors_sha256"],6)[:2],vectors(W/"vectors.bin",q["vectors_sha256"],4)])
 delta=x[1::2]-x[::2];v=delta/np.linalg.norm(delta,axis=1)[:,None]
 directions=[v[1],v[0],v[0]+v[1]]
 rows=[];O.mkdir(mode=0o700)
 with (O/"vectors.bin").open("xb") as f:
  f.write(struct.pack("<4i",0x49343831,41,6,2048))
  for i,s in enumerate(p["rows"]):
   j=i//2;assert s["id"]==p["rows"][i^1]["id"] and s["role"]==("recovery" if j<2 else "retained")
   a,b=split(delta[j],directions[j]);sign=1 if i%2==0 else -1
   f.write(np.stack([x[i],sign*a,sign*b]).astype("<f4").tobytes())
   rows.append(dict(**s,projection_norm=float(np.linalg.norm(a)),projected_energy_fraction=float(np.dot(a,a)/np.dot(delta[j],delta[j])),direction_fit_sources=[p["rows"][2*k]["id"] for k in ([1-j] if j<2 else [0,1])]))
 with (O/"inputs.txt").open("xb") as f:f.write((V/"inputs.txt").read_bytes())
 out=dict(rows=rows,source_sha256=sha(W/"result.json"),vectors_sha256=sha(O/"vectors.bin"),inputs_sha256=sha(O/"inputs.txt"),cosines=(v@v.T).tolist(),gates=dict(**p["gates"],selectivity_gap=.1),limits="Two exposed leave-one-source-out direction fits, one exposed retained control never used in direction fit. Pair-specific oracle projection amplitude uses source delta, not a deployable method. Equal-norm complement is one fixed negative perturbation, not all directions. No free generation or independent quality.")
 print("PLAN",put(O/"plan.json",out),json.dumps(dict(cosines=out["cosines"],fractions=[z["projected_energy_fraction"] for z in rows])),flush=True)
def analyze():
 p=rd(O/"plan.json");assert sha(O/"vectors.bin")==p["vectors_sha256"] and sha(O/"inputs.txt")==p["inputs_sha256"]
 prior=rd(W/"result.json",p["source_sha256"]);g=p["gates"];files={};rows=[]
 f=D/"i45-semantic-propagation-analyze-v1.py";assert sha(f)=="232ad522dc6e46a362f411ec9c5d3bcd5fd9da499d49200786d559fdd82dc7f5"
 sp=importlib.util.spec_from_file_location("capture",f);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
 for i,q in enumerate(p["rows"]):
  rec=[];logits=[]
  for mode in range(5):
   f=O/"raw"/f"{i}-{mode}.json";b=f.with_suffix(".bin")
   for z in (f,b):files[str(z.relative_to(O))]=sha(z)
   r=rd(f);x=np.fromfile(b,dtype="<f4").astype(np.float64)
   assert len(x)==120832 and np.isfinite(x).all() and r["mode"]==mode and r["patches"]==int(mode>=2) and r["argmax"]==int(x.argmax()) and abs(r["margin"]-(x[q["correct"]]-x[q["contrast"]]))<1e-6
   if mode:assert r["state_rel"]<=g["state_relative"]
   if mode>=2:assert r["target_rel"]<=1e-6 and r["delta_rel"]<=2
   rec.append(r);logits.append(x)
  f=V/"raw"/f"{i}-0.bin" if i<2 else W/"capture"/f"{i-2}-0.bin";assert sha(f)==prior["files"][str(f.relative_to(D))]
  hist=m.kl(np.fromfile(f,dtype="<f4").astype(np.float64),logits[0]);obs=m.kl(logits[0],logits[1]);selfk=m.kl(logits[1],logits[2]);a,b,c,d,e=rec
  witness=hist<=g["historical_kl"] and obs<=g["observer_kl"] and selfk<=g["self_kl"] and a["argmax"]==b["argmax"]==c["argmax"] and abs(a["margin"]-b["margin"])<=g["observer_margin"] and abs(b["margin"]-c["margin"])<=g["self_margin"] and c["delta_rel"]==0
  assert abs(d["delta_rel"]-e["delta_rel"])<=1e-6
  pd=d["margin"]-c["margin"];cd=e["margin"]-c["margin"];sign=1 if i%2==0 else -1
  target=q["role"]=="recovery"
  gate=sign*pd>=g["target_gain"] and sign*(pd-cd)>=g["selectivity_gap"] if target else d["margin"]>0 and pd>=-g["control_drop"] and d["argmax"]==c["argmax"]
  rows.append(dict(id=q["id"],variant=q["variant"],role=q["role"],witness=bool(witness),gate=bool(gate),projection_delta=pd,complement_delta=cd,margin_before=c["margin"],projection_margin=d["margin"],complement_margin=e["margin"],projection_argmax_changed=d["argmax"]!=c["argmax"],historical_kl=hist,observer_kl=obs,self_kl=selfk,modes=rec))
 assert len(files)==60 and len(rows)==6
 out=dict(status="ACTUAL_I48_CROSS_SOURCE_DIRECTION",plan_sha256=sha(O/"plan.json"),files=files,rows=rows,witness_gate=all(x["witness"] for x in rows),mechanism_gate=all(x["gate"] for x in rows),limits=p["limits"])
 print("RESULT",put(O/"result.json",out),json.dumps(rows),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
