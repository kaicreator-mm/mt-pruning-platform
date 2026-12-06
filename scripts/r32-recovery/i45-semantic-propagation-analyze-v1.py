"""I45 reuse exact I43 off logits, capture only missing layer states."""
import pathlib as P,json,struct,hashlib,math
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i43-semantic-span-source-v1";O=D/"i45-semantic-propagation-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h
 return json.loads(p.read_bytes())
def state(f,prompt,total,width,on,decision):
 with f.open("rb") as b:
  def ints(n):return struct.unpack("<"+"i"*n,b.read(n*4))
  assert ints(6)==(0x52333231,120832,prompt,total,width,on)
  pos=0;found=None
  while True:
   a,=ints(1)
   if a==-1:break
   n,nt=ints(2);assert a==pos and n==(min(32,prompt-pos) if pos<prompt else 1) and nt==(378 if on else 0);pos+=n
   match=pos==decision
   def floats(count):
    if not match:b.seek(count*4,1);return None
    z=np.frombuffer(b.read(count*4),dtype="<f4").astype(np.float64);assert len(z)==count and np.isfinite(z).all();return z
   x=floats(120832);ts={}
   for _ in range(nt):
    k,=ints(1);name=b.read(k).decode("ascii");c,=ints(1);v=floats(c)
    if match:assert name not in ts;ts[name]=v
   if match:assert found is None;found=(x,ts)
  assert pos==total and b.read(1)==b"" and found is not None
 return found
def kl(a,b):
 a=a-a.max();a=a-np.log(np.exp(a).sum());b=b-b.max();b=b-np.log(np.exp(b).sum());return float(np.sum(np.exp(a)*(a-b)))
def dist(a,b):
 assert a.shape==b.shape==(2048,)
 return dict(relative=float(np.linalg.norm(b-a)/max(np.linalg.norm(a),1e-30)),cosine=float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)))
def main():
 p=rd(O/"plan.json");assert sha(O/"inputs.txt")==p["inputs_sha256"]
 old=rd(I/"result.json",p["source_result_sha256"]);assert len(p["witnesses"])==8
 files={};rows=[];states={}
 for i,q in enumerate(p["witnesses"]):
  controls={};cap={};n=len(q["prompt"])
  for a,w in (("teacher",128),("fusion",64)):
   key=f'{a}/{q["old_row"]}-0.bin';f=I/key;assert sha(f)==old["files"][key]
   x,_=state(f,n,n+q["old_forced_count"],w,0,q["decision_pos"])
   f=O/a/f"{i}-1.bin";files[str(f.relative_to(O))]=sha(f)
   y,t=state(f,n,n+len(q["forced"]),w,1,q["decision_pos"])
   ma=float(x[q["correct"]]-x[q["contrast"]]);mb=float(y[q["correct"]]-y[q["contrast"]]);k=kl(x,y)
   assert abs(ma-q["expected_margins"][a])<1e-6
   ok=k<=.01 and x.argmax()==y.argmax() and abs(ma-mb)<=.25
   controls[a]=dict(valid=bool(ok),off_margin=ma,on_margin=mb,observer_kl=k,off_argmax=int(x.argmax()),on_argmax=int(y.argmax()))
   cap[a]=t
  states[q["id"],q["variant"]]=cap;rows.append(dict(id=q["id"],variant=q["variant"],controls=controls))
 pairs=[]
 for i in range(0,8,2):
  u,v=rows[i:i+2];assert u["id"]==v["id"] and u["variant"]=="context" and v["variant"]=="paraphrase"
  arms={}
  for a in ("teacher","fusion"):
   valid=u["controls"][a]["valid"] and v["controls"][a]["valid"]
   x,y=[states[u["id"],s][a] for s in ("context","paraphrase")]
   layers=[]
   if valid:
    for l in range(48):
     k=str(l);z={"layer":l,"residual":dist(x["l_out-"+k],y["l_out-"+k])}
     if l>0:
      for tag in ("ffn_norm","ffn_moe_out"):z[tag]=dist(x[tag+"-"+k],y[tag+"-"+k])
     layers.append(z)
   arms[a]=dict(valid=valid,layers=layers,margin_interaction=v["controls"][a]["off_margin"]-u["controls"][a]["off_margin"])
  pairs.append(dict(id=u["id"],role=p["witnesses"][i]["role"],arms=arms))
 assert len(files)==16
 o=O/"result.json"
 with o.open("x") as f:json.dump(dict(status="ACTUAL_I45_DISTINCT_TOKEN_LAYER_STATE_OBSERVATION",plan_sha256=sha(O/"plan.json"),files=files,rows=rows,pairs=pairs,limits=p["limits"]+" Layer residual/FFN distance is not attribution to attention, a specific expert or semantic causality."),f,sort_keys=True,allow_nan=False)
 print("RESULT",sha(o),json.dumps(rows),flush=True)
 for p in pairs:
  print(json.dumps(dict(id=p["id"],role=p["role"],arms={a:dict(valid=v["valid"],margin_interaction=v["margin_interaction"],selected_layers=[x for x in v["layers"] if x["layer"] in (0,3,15,30,33,47)]) for a,v in p["arms"].items()})),flush=True)
if __name__=="__main__":main()
