"""I21 bounded actual shared-prefix first divergence diagnosis.
Native panel is diagnosis only; never training/selection data for a new mask.
Replay prefix with existing 24-GPU-layer capture runtime; require greedy
token witness match to actual full-GPU server before interpreting states."""
import pathlib as P,hashlib,json,sys,struct
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i21-trajectory-bridge-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def put(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
A=R/"r32-anchor-fusion-native200-v1";B=R/"r32-i20-three-layer-native200-v1"
models={"fusion":"a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170","three":"45bebc988d1918a99aa78d8ae9b9be50b52411d48c942673d648717e7f1f685e","teacher":"5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"}
ids=[("direct-dev:zh-my:33","year_regression"),("direct-dev:zh-my:298","repeat_truncate"),("direct-dev:zh-my:370","repeat_truncate"),("direct-dev:zh-my:993","winter_semantic_improvement"),("direct-dev:my-zh:158","partial_numeric_improvement"),("direct-dev:my-zh:703","same_semantics_control")]
def prepare():
 p=rd(D/"i20-three-layer-eval-v1/paired-result.json","b295b456a325ec3cec7674e1627fbc3f6d6f6f7ae297c92e32476bc0eae10cdb")
 panel=rd(R/"r31-k64-small-v1/flores-zhmy200.json","2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63")
 by={r["id"]:r for r in panel["rows"]};rows=[]
 roots={"fusion":A,"three":B};journals={}
 for a,r in roots.items():
  z=rd(r/"complete.json");s=rd(r/"result.json",z["result_sha256"]);j=r/a/"runs.jsonl";assert sha(j)==s["metrics"][a]["journal_sha256"]
  assert s["metrics"][a]["model_sha256"]==models[a]
  journals[a]={v["id"]:v for v in map(json.loads,j.read_text().splitlines()) if not v["repeat"]}
 for id,kind in ids:
  x,y=[journals[a][id] for a in roots];a,b=x["raw_tokens"],y["raw_tokens"]
  k=next(i for i,(u,v) in enumerate(zip(a,b)) if u!=v);assert k>0
  prompt=by[id]["prompt_ids"];assert len(prompt)+k<=512
  raw={}
  for arm,j in zip(roots,(x,y)):
   for fn,h in (("request.json",j["request_sha256"]),("response.json",j["response_sha256"]),("server.log",j["server_log_sha256"])):
    f=roots[arm]/arm/j["request_directory"]/fn;assert sha(f)==h==p["verified_raw_sha256"][str(f.relative_to(R))];raw[str(f.relative_to(R))]=h
   req=rd(roots[arm]/arm/j["request_directory"]/"request.json");assert req["prompt"]==prompt
  rows.append(dict(id=id,kind=kind,direction=by[id]["direction"],prompt=prompt,common=a[:k],fusion_token=a[k],three_token=b[k],raw=raw))
 O.mkdir(mode=0o700)
 with (O/"inputs.txt").open("x") as f:
  f.write(str(len(rows))+"\n")
  for q in rows:f.write(f'{len(q["prompt"])} {len(q["common"])}\n'+" ".join(map(str,q["prompt"]+q["common"]))+"\n")
 print("PLAN",put(O/"plan.json",dict(rows=rows,model_hashes=models,inputs_sha256=sha(O/"inputs.txt"),limits="Six selected exposed native diagnostics; no training, no mask selection. First different greedy token may precede semantic error; same-prefix partial offload and observer can perturb logits. Only exact witnessed replay permits local interpretation.")),flush=True)
def last(p,n,k,width,on):
 b=p.read_bytes();assert struct.unpack_from("<6i",b)==(0x52333231,120832,n,n+k,width,on)
 off=24;pos=0;v=None;z=None
 while True:
  a,=struct.unpack_from("<i",b,off);off+=4
  if a==-1:break
  count,nt=struct.unpack_from("<2i",b,off);off+=8;assert a==pos and count==(min(32,n-pos) if pos<n else 1) and nt==(378 if on else 0);pos+=count
  v=np.frombuffer(b,dtype="<f4",count=120832,offset=off).astype(np.float64);off+=120832*4;z={}
  for _ in range(nt):
   ln,=struct.unpack_from("<i",b,off);off+=4;tag=b[off:off+ln].decode("ascii");off+=ln;cnt,=struct.unpack_from("<i",b,off);off+=4
   z[tag]=np.frombuffer(b,dtype="<f4",count=cnt,offset=off).astype(np.float64);off+=4*cnt
 assert pos==n+k and off==len(b) and np.isfinite(v).all();return v,z
def kl(a,b):
 a=a-a.max();a=a-np.log(np.exp(a).sum());b=b-b.max();b=b-np.log(np.exp(b).sum());return float(np.sum(np.exp(a)*(a-b)))
def rel(x,y):return float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30))
def analyze():
 p=rd(O/"plan.json");assert sha(O/"inputs.txt")==p["inputs_sha256"];files={};rows=[]
 for i,q in enumerate(p["rows"]):
  logits={};states={};n=len(q["prompt"]);k=len(q["common"])
  for a in models:
   for on in (0,1):
    f=O/a/f"{i}-{on}.bin";files[str(f.relative_to(O))]=sha(f);v,z=last(f,n,k,128 if a=="teacher" else 64,on);logits[a,on]=v
    if on:states[a]=z
  margins={a:float(logits[a,0][q["fusion_token"]]-logits[a,0][q["three_token"]]) for a in models}
  observer={a:dict(kl=kl(logits[a,0],logits[a,1]),argmax_match=int(logits[a,0].argmax())==int(logits[a,1].argmax())) for a in models}
  greedy={a:int(logits[a,0].argmax())==q[a+"_token"] for a in ("fusion","three")}
  gate=all(greedy.values()) and all(v["argmax_match"] and v["kl"]<=.01 for v in observer.values())
  layers=[]
  for l in range(48):
   z={}
   for tag in ("ffn_norm","l_out","ffn_moe_out"):
    if not l and tag=="ffn_moe_out":continue
    name=f"{tag}-{l}";t,a,b=[states[x][name] for x in ("teacher","fusion","three")]
    z[tag]=dict(fusion_to_teacher=rel(t,a),three_to_teacher=rel(t,b),three_to_fusion=rel(a,b))
   layers.append(dict(layer=l,distances=z))
  rows.append(dict(id=q["id"],kind=q["kind"],direction=q["direction"],common_tokens=k,greedy_witness=greedy,observer=observer,witness_gate=gate,margins=margins,teacher_kl={a:kl(logits["teacher",0],logits[a,0]) for a in ("fusion","three")},layers=layers))
 out=dict(status="ACTUAL_I21_TRAJECTORY_BRIDGE_DIAGNOSTIC",plan_sha256=sha(O/"plan.json"),files=files,rows=rows,witness_count=sum(r["witness_gate"] for r in rows),limits=p["limits"]+" Cross-model distances on shared token prefix still have different model hidden states. Not causal layer attribution or semantic qualification.")
 print("RESULT",put(O/"result.json",out),json.dumps([{k:v for k,v in r.items() if k!="layers"} for r in rows]),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
