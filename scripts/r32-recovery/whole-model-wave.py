"""Whole-model finetune trajectory comparison, reuse pinned original traces.
12 length-stratified historical calibration prompts, 3 new models, on/off separate.
No training, not a new independent quality panel.
"""
import pathlib as P,json,hashlib,sys,struct,collections as C
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"whole-model-wave-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p):return json.loads(p.read_text())
def check(p,h):assert sha(p)==h,str(p)
def save(p,x):
 with p.open("x") as f:json.dump(x,f,indent=2,allow_nan=False,sort_keys=True)
 return sha(p)
models={"teacher":"5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619","base":"de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d","s214":"e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956","s250":"b4f307f1307a859a220ae15ffd727a8595cf74ff7a20d07a57bab6ddc2ac0667","fusion":"a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"}
def prepare():
 check(D/"plan.json","a011fedf8d08d01786d6c4a0b99db993788c3f8b826c21569dbf6d9afd18e9f6")
 check(D/"capture-complete.json","cfbea8eca945406a89a835d31c5288e9ca90d79f48eed1242fd0d712a71cf74d")
 p=rd(D/"plan.json");c=rd(D/"capture-complete.json");assert c["plan_sha256"]==sha(D/"plan.json")
 rows=[]
 for d in ("zh-my","my-zh"):
  a=sorted([(i,r) for i,r in enumerate(p["rows"]) if r["direction"]==d],key=lambda x:(len(x[1]["prompt_ids"]),x[1]["id"]))
  for k in range(6):
   i,r=a[(2*k+1)*len(a)//12];r=dict(r,source_index=i);refs={}
   for model,folder in (("teacher","teacher"),("base","student")):
    for on in (0,1):
     n=f"{folder}/{i}-{on}.bin";check(D/n,c["files"][n]["sha256"]);refs[f"{model}/{on}"]=c["files"][n]["sha256"]
   rows.append(dict(r,existing_traces=refs))
 assert len(rows)==12 and len({r["id"] for r in rows})==12
 O.mkdir(mode=0o700)
 with (O/"inputs.txt").open("x") as f:
  f.write(str(len(rows))+"\n")
  for r in rows:f.write(f'{len(r["prompt_ids"])} 8\n'+" ".join(map(str,r["prompt_ids"]+r["prefix"]))+"\n")
 print("PLAN",save(O/"plan.json",{"status":"SAME_PREFIX_FINETUNING_COMPONENT_WAVE_NOT_TRAINING","models":models,"rows":rows,"input_sha256":sha(O/"inputs.txt"),"source_plan_sha256":sha(D/"plan.json"),"source_capture_sha256":sha(D/"capture-complete.json"),"runtime_hashes":p["runtime_hashes"],"limits":"12 deterministic length-stratified previously used calibration examples, fixed first8 historical teacher tokens, not independent; teacher Q4 vs MP students confounded; same partial-offload probe, on-hook state diagnostics separate from no-hook logits; cross-state output difference not causal local delta."}),"INPUT",sha(O/"inputs.txt"),flush=True)
def read_trace(path,row,width,on):
 b=path.read_bytes();s=len(row["prompt_ids"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+8,width,on)
 o=24;pos=0;out=[]
 def ints(n):
  nonlocal o
  a=struct.unpack_from("<"+"i"*n,b,o);o+=4*n;return a
 def fl(n):
  nonlocal o
  a=np.frombuffer(b,dtype="<f4",count=n,offset=o).astype(np.float64);o+=n*4;assert np.isfinite(a).all();return a
 while True:
  a,=ints(1)
  if a==-1:break
  n,nt=ints(2);assert a==pos and n==(min(32,s-pos) if pos<s else 1) and nt==(378 if on else 0)
  x=fl(120832);ts={}
  for _ in range(nt):
   k,=ints(1);name=b[o:o+k].decode("ascii");o+=k;cnt,=ints(1);assert name not in ts;ts[name]=fl(cnt)
  pos+=n;out.append((pos-1,"prefill" if a<s else "decode",x,ts))
 assert pos==s+8 and o==len(b)
 return out
def kl(a,b):
 def lp(x):
  z=x-x.max();return z-np.log(np.exp(z).sum())
 a,b=lp(a),lp(b);return float(np.sum(np.exp(a)*(a-b)))
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30))
def analyze():
 p=rd(O/"plan.json");check(O/"inputs.txt",p["input_sha256"]);check(D/"plan.json",p["source_plan_sha256"]);check(D/"capture-complete.json",p["source_capture_sha256"]);assert p["models"]==models
 m=rd(R/"r28-mask-design/out/mask-robust64.json");m=m.get("kept") or m
 assert hashlib.sha256(json.dumps(m,sort_keys=True,separators=(",",":")).encode()).hexdigest()=="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3"
 files={};positions=[];layers=[]
 for i,row in enumerate(p["rows"]):
  tr={}
  for name in models:
   for on in (0,1):
    if name in ("teacher","base"):
     path=D/("teacher" if name=="teacher" else "student")/f'{row["source_index"]}-{on}.bin';check(path,row["existing_traces"][f"{name}/{on}"])
    else:path=O/name/f"{i}-{on}.bin"
    files[str(path.relative_to(D))]=sha(path);tr[name,on]=read_trace(path,row,128 if name=="teacher" else 64,on)
  for steps in zip(*(tr[k] for k in tr)):
   z=dict(zip(tr,steps));pos,phase,teacher,_=z["teacher",0];assert all(v[:2]==(pos,phase) for v in steps)
   base=z["base",0][2];tt=z["teacher",1][3];bt=z["base",1][3]
   for name in ("base","s214","s250","fusion"):
    a=z[name,0][2];st=z[name,1][3]
    positions.append(dict(id=row["id"],direction=row["direction"],phase=phase,position=pos,model=name,teacher_kl=kl(teacher,a),base_kl=kl(base,a),teacher_argmax=int(teacher.argmax())==int(a.argmax()),observer_argmax=int(a.argmax())==int(z[name,1][2].argmax()),observer_kl=kl(a,z[name,1][2])))
    for l in range(48):
     k=str(l);r=dict(id=row["id"],direction=row["direction"],phase=phase,position=pos,model=name,layer=l)
     for tag in ("ffn_norm","l_out"):
      t=tag+"-"+k;r[tag+"_teacher_rel"]=rel(tt[t],st[t]);r[tag+"_base_rel"]=rel(bt[t],st[t])
     if l:
      t="ffn_moe_out-"+k;r["moe_teacher_rel"]=rel(tt[t],st[t]);r["moe_base_rel"]=rel(bt[t],st[t])
      route=lambda v,teacher:set(int(x) if teacher else m[k][int(x)] for x in v["ffn_moe_topk-"+k])
      a0,b0,c0=route(tt,True),route(bt,False),route(st,False)
      assert len(a0)==len(b0)==len(c0)==8
      r["route_teacher_overlap"]=len(a0&c0);r["route_base_overlap"]=len(b0&c0)
     layers.append(r)
 assert len(files)==120
 def bal(a,k):
  by=C.defaultdict(list)
  for r in a:by[r["id"]].append(float(r[k]))
  return float(np.mean([np.mean(v) for v in by.values()]))
 groups={};ls={}
 for d in ("zh-my","my-zh"):
  for ph in ("prefill","decode"):
   for m0 in ("base","s214","s250","fusion"):
    key="/".join((d,ph,m0));a=[r for r in positions if (r["direction"],r["phase"],r["model"])==(d,ph,m0)]
    groups[key]={"positions":len(a),"samples":len({r["id"] for r in a}),**{k:bal(a,k) for k in ("teacher_kl","base_kl","teacher_argmax","observer_argmax","observer_kl")}}
    b=[r for r in layers if (r["direction"],r["phase"],r["model"])==(d,ph,m0)];ls[key]=[]
    for l in range(48):
     rr=[r for r in b if r["layer"]==l];ls[key].append(dict(layer=l,**{k:bal(rr,k) for k in ("ffn_norm_teacher_rel","ffn_norm_base_rel","l_out_teacher_rel","l_out_base_rel")+(("moe_teacher_rel","moe_base_rel","route_teacher_overlap","route_base_overlap") if l else ())}))
 ph=save(O/"positions.json",positions);lh=save(O/"layers.json",layers)
 print("RESULT",save(O/"result.json",{"status":"ACTUAL_WHOLE_MODEL_TRAJECTORY_OBSERVATION","plan_sha256":sha(O/"plan.json"),"files":files,"positions_sha256":ph,"layers_sha256":lh,"groups":groups,"layers":ls,"limits":p["limits"]}),json.dumps(groups),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
