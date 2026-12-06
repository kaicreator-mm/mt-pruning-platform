"""I42 exact source-bound L30 deleted-only and full local oracle vectors.
Offline teacher computation on recorded student h; not a deployable predictor."""
import pathlib as P,hashlib,json,sys,importlib.util
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i39-source-form-route-v1";O=D/"i42-l30-joint-oracle-v1"
s=importlib.util.spec_from_file_location("route",D/"i11-task-route.py");m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.sha(D/"i11-task-route.py")=="5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633"
old=m.rd(I/"result.json","79982e1f1403963d1b5ec5065cd400ba735b26c104c9b21c3a90c8467c0b2893")
p=m.rd(I/"plan.json",old["plan_sha256"]);assert old["valid_pairs"]==4 and len(p["rows"])==8
mask=m.rd(R/"r28-mask-design/out/mask-robust64.json","b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3");mask=mask.get("kept") or mask
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
paths={"teacher":R/"r30-fast-teacher-v1/k128-q4_k_m.gguf","AF":D/"anchor-fusion-v1/k64-q4mp.gguf"}
for a,f in paths.items():assert m.sha(f)==m.MODELS[a][0]
readers={a:gguf.GGUFReader(f) for a,f in paths.items()};ts={a:{t.name:t for t in z.tensors} for a,z in readers.items()}
states=[];files={}
for i,q in enumerate(p["rows"]):
 z={};logits={};kls={}
 assert old["rows"][i]["valid"] and (old["rows"][i]["id"],old["rows"][i]["variant"])==(q["id"],q["variant"])
 for a,w in (("teacher",128),("AF",64)):
  name="fusion" if a=="AF" else a
  for mode,on in (("on",1),("off",0)):
   f=I/(name+"-"+mode)/f"{i}-{on}.bin";key=str(f.relative_to(I));h=m.sha(f);assert h==old["files"][key];files[key]=h
   _,logits[a,mode],cap=m.trace(f,len(q["prompt"]),len(q["prompt"])+1,w,on)[-1]
   if on:z[a]=cap
  kls[a]=m.kl(logits[a,"off"],logits[a,"on"])
  assert kls[a]<=.01 and logits[a,"off"].argmax()==logits[a,"on"].argmax()
 assert logits["AF","off"].argmax()==q["expected_fusion_next"]
 states.append(dict(group=q["role"],id=q["id"],kind=q["variant"],direction="zh-my",states=z,observer_kl=kls["AF"]))
assert len(states)==8 and len(files)==32
O.mkdir(mode=0o700)
used={};rows=[];vectors=[]
prior=m.rd(D/"i40-source-form-components-v1/result.json","ccc41919644649081b73187fe49ebae1d0b50033ab9761ddb423ff62a44f3a9a");assert prior["reconstruction_gate"]
prior_rows={(r["id"],r["kind"]):r for r in prior["rows"] if r["layer"]==30}
def raw(a,n,i=None):
 t=ts[a][n];v=t.data if i is None else t.data[i]
 key=f"{a}/{n}/{i}";h=hashlib.sha256(v.tobytes()).hexdigest()
 if key in used:assert used[key]==h
 assert prior["weight_hashes"][key]==h,key
 used[key]=h
 x=gguf.quants.dequantize(v,t.tensor_type).astype(np.float32,copy=False);assert np.isfinite(x).all();return x
def route(z,l,keep=None):
 k=str(l);ids=list(map(int,z["ffn_moe_topk-"+k]));ids=ids if keep is None else [keep[e] for e in ids];w=z["ffn_moe_weights_scaled-"+k];assert len(set(ids))==8 and np.isclose(sum(w),2.826,atol=1e-4);return ids,w
def rel(x,y):return float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30))
def cos(x,y):
 den=np.linalg.norm(x)*np.linalg.norm(y);return float(x@y/den) if den>1e-30 else 0.
# Fixed four layers, one large route change per recovery (15,30), regression (33), plus prior early layer3 control. All eight states at every layer.
for l in (30,):
 k=str(l);keep=mask[k];assert len(keep)==64 and len(set(keep))==64
 prefix=f"blk.{l}.";W=raw("teacher",prefix+"ffn_gate_inp.weight");B=raw("teacher",prefix+"exp_probs_b")
 assert W.shape==(128,2048) and B.shape==(128,)
 def reroute(h,allowed):
  z=W@h.astype(np.float32);p=1/(1+np.exp(-np.clip(z,-80,80)));score=p+B
  ids=sorted(allowed,key=lambda e:(-float(score[e]),e))[:8];w=p[ids].astype(np.float64);return ids,w/w.sum()*2.826
 # Batch only required (expert, hidden) pairs; avoid all-expert search.
 req={"teacher":{},"AF":{}};work=[]
 def add(a,expert,idx,which):
  req[a].setdefault(expert,set()).add((idx,which))
 for i,r in enumerate(states):
  t,s=r["states"]["teacher"],r["states"]["AF"];ht=t["ffn_norm-"+k];hs=s["ffn_norm-"+k]
  ti,tw=route(t,l);si,sw=route(s,l,keep);rt,rw=reroute(ht,range(128));fi,fw=reroute(hs,range(128));ci,cw=reroute(hs,keep)
  # teacher-side routing bridge validates formula and actual quantized router.
  route_ok=set(ti)==set(rt) and max(abs(float(tw[j])-float(rw[rt.index(e)])) for j,e in enumerate(ti))<=.005
  for e in ti:add("teacher",e,i,"teacher")
  for e in set(fi+ci+si):add("teacher",e,i,"AF")
  for e in si:add("AF",e,i,"AF")
  work.append((ti,tw,si,sw,fi,fw,ci,cw,route_ok))
 vals={}
 for a,experts in req.items():
  for e,positions in sorted(experts.items()):
   local=e if a=="teacher" else keep.index(e);mat=[]
   for tag,shape in (("gate",(768,2048)),("up",(768,2048)),("down",(2048,768))):
    w=raw(a,prefix+f"ffn_{tag}_exps.weight",local);assert w.shape==shape;mat.append(w)
   idx=sorted(positions);X=np.stack([states[i]["states"][which]["ffn_norm-"+k] for i,which in idx]).astype(np.float32)
   G=X@mat[0].T;U=X@mat[1].T;Y=((G/(1+np.exp(-np.clip(G,-80,80))))*U)@mat[2].T;assert np.isfinite(Y).all()
   for (i,which),y in zip(idx,Y):vals[a,e,i,which]=y.astype(np.float64)
 def mix(a,i,which,ids,ws):return sum(float(w)*vals[a,e,i,which] for e,w in zip(ids,ws))
 for i,r in enumerate(states):
  ti,tw,si,sw,fi,fw,ci,cw,route_ok=work[i];t,s=r["states"]["teacher"],r["states"]["AF"]
  tr=mix("teacher",i,"teacher",ti,tw);A=mix("AF",i,"AF",si,sw)
  T=mix("teacher",i,"AF",fi,fw);C=mix("teacher",i,"AF",ci,cw);S=mix("teacher",i,"AF",si,sw)
  # T-A = deleted D + retained redistribution M + actual route R + representation P
  Z=sum((float(w)*vals["teacher",e,i,"AF"] for e,w in zip(fi,fw) if e not in keep),np.zeros(2048))
  M=T-Z-C;Rr=C-S;Pp=S-A;total=T-A
  assert np.allclose(total,Z+M+Rr+Pp,atol=1e-10)
  n=max(np.linalg.norm(T),1e-30);den=max(np.linalg.norm(total),1e-30)
  # Oracle lower error if exact component restored; no actual deployable predictor.
  terms={"deleted":Z,"redistribution":M,"actual_route":Rr,"retained_representation":Pp}
  # Per-deleted-expert contribution vector on exact student hidden state, not route frequency.
  deleted_experts=[]
  for e,w in zip(fi,fw):
   if e in keep:continue
   v=float(w)*vals["teacher",e,i,"AF"]
   deleted_experts.append(dict(expert=e,weight=float(w/2.826),norm=float(np.linalg.norm(v)/n),alignment=cos(v,total),oracle_remaining=float(np.linalg.norm(total-v)/den)))
  row=dict(deleted_experts=deleted_experts,group=r["group"],id=r["id"],kind=r["kind"],direction=r["direction"],layer=l,teacher_route_bridge=route_ok,teacher_reconstruction=rel(t["ffn_moe_out-"+k],tr),student_reconstruction=rel(s["ffn_moe_out-"+k],A),observer_kl=r["observer_kl"],full_same_state_ids=fi,restricted_ids=ci,actual_ids=si,teacher_actual_ids=ti,teacher_hidden_route_overlap=len(set(fi)&set(ti)),same_state_deleted_mass=float(sum(w for e,w in zip(fi,fw) if e not in keep)/2.826),error=float(np.linalg.norm(total)/n),component_norm={key:float(np.linalg.norm(v)/n) for key,v in terms.items()},component_alignment={key:cos(v,total) for key,v in terms.items()},oracle_remaining_ratio={key:float(np.linalg.norm(total-v)/den) for key,v in terms.items()},cancellation_ratio=float(sum(np.linalg.norm(v) for v in terms.values())/den))
  ref=prior_rows[(r["id"],r["kind"])];assert ref["full_same_state_ids"]==fi and ref["actual_ids"]==si and abs(ref["error"]-row["error"])<1e-5
  y=s["ffn_moe_out-"+k];h=s["ffn_norm-"+k];joint=T-y
  assert rel(y,A)<=.15 and route_ok and rel(t["ffn_moe_out-"+k],tr)<=.15
  assert np.allclose(joint,Z+M+Rr+Pp+(A-y),atol=1e-10)
  ratios=[float(np.linalg.norm(v)/max(np.linalg.norm(y),1e-30)) for v in (Z,joint)]
  assert max(ratios)<=2.0,ratios
  vectors.append(np.stack([h,y,Z,joint]).astype("<f4"))
  rows.append(dict(id=r["id"],variant=r["kind"],full_route=fi,actual_route=si,deleted_only_rel=ratios[0],joint_rel=ratios[1],reconstruction_residual_rel=rel(y,A)))
 print("LAYER",l,"rows",len(rows),flush=True)
assert len(rows)==len(vectors)==8
import struct
with (O/"vectors.bin").open("xb") as f:
 f.write(struct.pack("<4i",0x49343231,30,8,2048))
 for v in vectors:
  assert v.shape==(4,2048) and np.isfinite(v).all();f.write(v.tobytes())
cases=[]
with (O/"inputs.txt").open("x") as f:
 f.write("8\n")
 for q,r in zip(p["rows"],rows):
  assert (q["id"],q["variant"])==(r["id"],r["variant"])
  target=q["role"]=="recovered" and q["variant"]=="context"
  natural=q["expected_fusion_next"];other=q["other_next"]
  c=dict(**q,target=target,preferred=other if target else natural,against=natural if target else other)
  cases.append(c);f.write(f'{len(q["prompt"])} {c["preferred"]} {c["against"]}\n'+" ".join(map(str,q["prompt"]))+"\n")
assert sum(q["target"] for q in cases)==2
out=dict(status="I42_FROZEN_SOURCE_BOUND_ORACLE",rows=cases,vector_rows=rows,files=files,weight_hashes=used,source_result_sha256=m.sha(I/"result.json"),component_result_sha256=m.sha(D/"i40-source-form-components-v1/result.json"),vectors_sha256=m.sha(O/"vectors.bin"),inputs_sha256=m.sha(O/"inputs.txt"),gates=dict(historical_kl=.0001,observer_kl=.01,observer_margin_abs=.25,state_relative=.02,delta_rel_max=2.0,target_gain=.05,control_drop=.25),limits="Recorded exact student state, single L30 last-token intervention; deleted vector Z vs joint T-A_observed (includes reconstruction residual). Source-specific offline oracle, not feasible production path. Two observed target branches and six controls; first token divergence not semantic boundary. No mask, training, or independent quality.")
print("PLAN",m.put(O/"plan.json",out),json.dumps(rows),flush=True)
