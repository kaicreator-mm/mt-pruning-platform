"""I16: retained expert output affine-span ceiling and source-isolated down-projection ridge. Actual GGUF and weighted expert activations; no model mutation."""
import pathlib as P,hashlib,json,sys,importlib.util
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i11-task-route-v1";J=D/"i14-cross-layer-new-source-v1";O=D/"i15-same-state-v1"; OUT=D/"i16-retained-compensation-v1"
s=importlib.util.spec_from_file_location("route",D/"i11-task-route.py");m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.sha(D/"i11-task-route.py")=="5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633"
old=m.rd(I/"result.json","62b2286021fbd89ca570fb2982b55f8dd1dd70dcde576b35a93ff362cffed40a")
new=m.rd(J/"result.json","c4b92a9e94f3b4eea1126898f78b5bd5f7cb8bb473aec665d296d85ad6acd70c")
p0=m.rd(I/"plan.json",old["plan_sha256"]);p1=m.rd(J/"plan.json",new["plan_sha256"])
mask=m.rd(R/"r28-mask-design/out/mask-robust64.json","b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3");mask=mask.get("kept") or mask
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
paths={"teacher":R/"r30-fast-teacher-v1/k128-q4_k_m.gguf","AF":D/"anchor-fusion-v1/k64-q4mp.gguf"}
for a,f in paths.items():assert m.sha(f)==m.MODELS[a][0]
readers={a:gguf.GGUFReader(f) for a,f in paths.items()};ts={a:{t.name:t for t in z.tensors} for a,z in readers.items()}
states=[];files={}
prior=m.rd(O/"result.json","0cafa05fe25e4985a7826c5850e2ad5fe6466332fc24fddac48c81c25b7b14be");assert prior["reconstruction_gate"]
for group,p,teacher,student,receipt in (("selection",p0,I/"teacher",I/"AF",old),("replication",p1,J/"teacher",O/"AF",new)):
 for i,q in enumerate(p["rows"]):
  z={};logits={}
  traces={}
  for a,folder,w in (("teacher",teacher,128),("AF",student,64)):
   f=folder/f"{i}-1.bin";h=m.sha(f);files[str(f.relative_to(D))]=h
   if group=="selection":assert h==receipt["files"][str(f.relative_to(I))]
   elif a=="teacher":assert h==receipt["files"][str(f.relative_to(J))]
   assert h==prior["files"][str(f.relative_to(D))];traces[a]=m.trace(f,len(q["prompt"]),len(q["prompt"])+1,w,1);_,logits[a],z[a]=traces[a][-1]
  if group=="replication":
   f=J/"off"/f"{i}-0.bin";assert m.sha(f)==new["files"][str(f.relative_to(J))]
   _,off,_=m.trace(f,len(q["prompt"]),len(q["prompt"])+1,64,0)[-1]
   kl=m.kl(off,logits["AF"]);assert kl<=.01 and int(off.argmax())==int(logits["AF"].argmax())
  else:kl=old["margins"][i]["models"]["AF"]["observer_kl"]
  assert [v[0] for v in traces["teacher"]]==[v[0] for v in traces["AF"]]
  for a,b in zip(traces["teacher"],traces["AF"]):
   states.append(dict(group=group,id=q["id"],kind=q["kind"],direction=q["direction"],states={"teacher":a[2],"AF":b[2]},observer_kl=kl,position=a[0],decision=a[0]==len(q["prompt"])-1))
assert len({r["id"] for r in states})==8 and sum(r["decision"] for r in states)==8
OUT.mkdir(mode=0o700)
print("STATES",len(states),flush=True)
used={};rows=[]
def raw(a,n,i=None):
 t=ts[a][n];v=t.data if i is None else t.data[i]
 key=f"{a}/{n}/{i}";h=hashlib.sha256(v.tobytes()).hexdigest()
 if key in used:assert used[key]==h
 used[key]=h
 x=gguf.quants.dequantize(v,t.tensor_type).astype(np.float32,copy=False);assert np.isfinite(x).all();return x
def route(z,l,keep=None):
 k=str(l);ids=list(map(int,z["ffn_moe_topk-"+k]));ids=ids if keep is None else [keep[e] for e in ids];w=z["ffn_moe_weights_scaled-"+k];assert len(set(ids))==8 and np.isclose(sum(w),2.826,atol=1e-4);return ids,w
def rel(x,y):return float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30))
def cos(x,y):
 den=np.linalg.norm(x)*np.linalg.norm(y);return float(x@y/den) if den>1e-30 else 0.
# Four predeclared layers: two early high deleted-mass layers and the I13 pair.
for l in (3,43):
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
 vals={};features={}
 for a,experts in req.items():
  for e,positions in sorted(experts.items()):
   local=e if a=="teacher" else keep.index(e);mat=[]
   for tag,shape in (("gate",(768,2048)),("up",(768,2048)),("down",(2048,768))):
    w=raw(a,prefix+f"ffn_{tag}_exps.weight",local);assert w.shape==shape;mat.append(w)
   idx=sorted(positions);X=np.stack([states[i]["states"][which]["ffn_norm-"+k] for i,which in idx]).astype(np.float32)
   G=X@mat[0].T;U=X@mat[1].T;act=(G/(1+np.exp(-np.clip(G,-80,80))))*U;Y=act@mat[2].T;assert np.isfinite(Y).all()
   if a=="AF":
    for (i,which),z in zip(idx,act):features[e,i]=z.astype(np.float64)
   for (i,which),y in zip(idx,Y):vals[a,e,i,which]=y.astype(np.float64)
 def mix(a,i,which,ids,ws):return sum(float(w)*vals[a,e,i,which] for e,w in zip(ids,ws))
 X=[];Y=[];norms=[];local=[]
 for i,r in enumerate(states):
  ti,tw,si,sw,fi,fw,ci,cw,route_ok=work[i];t,s=r["states"]["teacher"],r["states"]["AF"]
  tr=mix("teacher",i,"teacher",ti,tw);A=mix("AF",i,"AF",si,sw)
  T=mix("teacher",i,"AF",fi,fw);C=mix("teacher",i,"AF",ci,cw);S=mix("teacher",i,"AF",si,sw)
  # Upper bound: arbitrary signed 8 output coefficients with fixed sum.
  # Orthogonal projection onto differences from slot8, not deployable coefficients.
  total=T-A;den=max(np.linalg.norm(total),1e-30)
  cols=np.column_stack([vals["AF",e,i,"AF"] for e in si]);basis=cols[:,:7]-cols[:,7,None]
  coef=np.linalg.lstsq(basis,total,rcond=1e-8)[0]
  affine=float(np.linalg.norm(total-basis@coef)/den)
  # Weighted intermediate activations are exactly the inputs to a linear
  # retained down-projection update. Block-sparse feature vector, no extra calls.
  x=np.zeros((64,768),dtype=np.float64)
  for e,w in zip(si,sw):x[keep.index(e)]=float(w)*features[e,i]
  norm=max(np.linalg.norm(A),1e-30);X.append(x.ravel()/norm);Y.append(total/norm);norms.append(norm)
  local.append(dict(group=r["group"],id=r["id"],kind=r["kind"],direction=r["direction"],layer=l,position=r["position"],decision=r["decision"],teacher_route_bridge=route_ok,teacher_reconstruction=rel(t["ffn_moe_out-"+k],tr),student_reconstruction=rel(s["ffn_moe_out-"+k],A),affine_oracle_remaining=affine,affine_rank=int(np.linalg.matrix_rank(basis)),baseline_residual=float(den/norm)))
 X=np.stack(X);Y=np.stack(Y)
 fit=np.array([i for i,r in enumerate(local) if r["group"]=="selection"]);hold=np.array([i for i,r in enumerate(local) if r["group"]=="replication"])
 assert not ({local[i]["id"] for i in fit}&{local[i]["id"] for i in hold})
 # Equal source weighting; fixed ridge, no hyperparameter search.
 counts={r["id"]:sum(q["id"]==r["id"] for q in local) for r in local}
 w=np.array([1/np.sqrt(counts[local[i]["id"]]) for i in fit]);xf=X[fit]*w[:,None];yf=Y[fit]*w[:,None];K=xf@xf.T;reg=.1*np.trace(K)/len(fit);assert reg>0
 dual=np.linalg.solve(K+reg*np.eye(len(fit)),yf)
 pred=(X@xf.T)@dual
 # Rank <= number of fit states; never export or apply weights here.
 for i,r in enumerate(local):
  n=max(np.linalg.norm(Y[i]),1e-30);r["ridge_remaining"]=float(np.linalg.norm(Y[i]-pred[i])/n);r["ridge_prediction_norm_relative"]=float(np.linalg.norm(pred[i])/n);r["fit_count"]=len(fit);r["holdout_count"]=len(hold);rows.append(r)
 print("LAYER",l,"fit",len(fit),"hold",len(hold),flush=True)
assert len(rows)==2*len(states)
gate=all(x["teacher_route_bridge"] and max(x["teacher_reconstruction"],x["student_reconstruction"])<=.15 for x in rows)
summary={}
for l in (3,43):
 for group in ("selection","replication"):
  rr=[x for x in rows if x["group"]==group and x["layer"]==l]
  for scope in ("all","decision"):
   r=[x for x in rr if scope=="all" or x["decision"]]
   by={}
   for id in sorted({x["id"] for x in r}):
    z=[x for x in r if x["id"]==id];by[id]={k:float(np.mean([x[k] for x in z])) for k in ("affine_oracle_remaining","ridge_remaining")}
   summary[f"{l}/{group}/{scope}"]=dict(states=len(r),sources=len(by),by_source=by,affine_mean=float(np.mean([z["affine_oracle_remaining"] for z in by.values()])),ridge_mean=float(np.mean([z["ridge_remaining"] for z in by.values()])),ridge_sources_improved=sum(z["ridge_remaining"]<1 for z in by.values()))
# Deliberately scoped screening gates: both fixed layers require all four
# holdout decision source ratios <=1.05 and mean <=.85; no threshold sweep.
admit=gate and all(summary[f"{l}/replication/decision"]["ridge_mean"]<=.85 and all(z["ridge_remaining"]<=1.05 for z in summary[f"{l}/replication/decision"]["by_source"].values()) for l in (3,43))
out=dict(status="ACTUAL_I16_RETAINED_COMPENSATION_SCREEN",files=files,weight_hashes=used,rows=rows,summary=summary,reconstruction_gate=gate,local_screen_pass=admit,limits="8 previously exposed TRAIN sources, I11 fit and I14 holdout by source ID, chunk-endpoints plus decision positions. Neither independent nor unseen at project level. Unconstrained signed affine oracle upper bound only; ridge models a linear retained down-proj update, not actual exported/deployed weights. No translation or causal claim. Fixed two layers, ridge .1 mean Gram diagonal, no hyperparameter search.")
print("RESULT",m.put(OUT/"result.json",out),json.dumps(dict(reconstruction_gate=gate,local_screen_pass=admit,summary=summary,weight_hashes=len(used))),flush=True)
