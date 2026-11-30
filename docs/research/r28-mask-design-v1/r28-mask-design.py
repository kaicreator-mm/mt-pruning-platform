"""R28 candidate mask design from the frozen R19 teacher routing-mass aggregate.
(1) guarded64: P12-style global guarded MILP at K=64 (same constraints as guarded96).
(2) swap8-96: guarded96 plus up to eight single swaps from the actual route attribution.
Routing mass is a calibration proxy only; translation quality is measured by the physical
panel run. Usage: python -B r28-mask-design.py <r19root> <repo research dir> <out dir>
"""
import hashlib,json,math,struct,zipfile,pathlib,sys
sys.path.insert(0,"/home/cc/.cache/mt-pruning/r28-pylib")
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
R19=pathlib.Path(sys.argv[1]);RES=pathlib.Path(sys.argv[2]);OUT=pathlib.Path(sys.argv[3]);OUT.mkdir(parents=True,exist_ok=True)
PINS={"stats.npz":"8190126a4e69943cd7bceb5f136b8ca9b9201c06bda005b2d24ffd9b229a4169","stats.json":"aa1092914aaa4310397a9e87e9dd3d4897bba9e2cda7001481487fd7d5912c72","corpus.jsonl":"9caa788d82dea867889bdac6e62c0f1a3ff1b6d4b3ccd7cad19ba74c5a98a0c4","selection.json":"c22ca86e4ec9cda75d23ff7fda47f2edb07a8b3e44e837d99f6dafe46a76cc41"}
def need(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return sha(json.dumps(x,sort_keys=True,separators=(",",":")).encode())
def raw(n):return next(p for p in (R19/n,R19/"baseline"/n,R19/"corpus"/n) if p.exists()).read_bytes()
for k,v in PINS.items():need(sha(raw(k))==v,k+" pin")
summary=json.loads(raw("stats.json"));dirs=summary["directions"];layers=summary["layers"];D,L,E=len(dirs),len(layers),128
need(D==6 and layers==list(range(1,48)) and summary["sentences"]==dict.fromkeys(dirs,24),"axes")
sel=json.loads(raw("selection.json"))
def npy(z,name,dtype,shape):
 b=z.read(name+".npy");need(b[:6]==b"\x93NUMPY" and b[6] in (1,2,3),"npy magic")
 nbytes=2 if b[6]==1 else 4;start=8+nbytes;n=int.from_bytes(b[8:start],"little")
 p=b[start+n:];need(len(p)==8*math.prod(shape),"bytes "+name)
 return np.frombuffer(p,dtype="<i8" if dtype=="<i8" else "<f8").reshape(shape).copy()
with zipfile.ZipFile(R19/"baseline/stats.npz") as z:
 need(set(z.namelist())=={n+".npy" for n in ["sentences","count_prefill","count_decode","mass_prefill","mass_decode","tokens_prefill","tokens_decode"]},"members")
 need(list(npy(z,"sentences","<i8",(D,)))==[24]*D,"sentences")
 C={p:npy(z,"count_"+p,"<i8",(D,L,E)) for p in ("prefill","decode")};M={p:npy(z,"mass_"+p,"<f8",(D,L,E)) for p in ("prefill","decode")}
 for p in ("prefill","decode"):
  ts=npy(z,"tokens_"+p,"<i8",(D,));need((C[p].sum(axis=2)==ts[:,None]*8).all(),"count coverage "+p)
  need(np.isfinite(M[p]).all() and (M[p]>=0).all() and (M[p].sum(axis=(0,2))>0).all(),"mass coverage "+p)
def share(v):return v/v.sum(axis=-1,keepdims=True)
# groups[g] = (direction index, phase); share vectors per (layer, group)
groups=[(di,p) for di in range(D) for p in ("prefill","decode")]
G=len(groups)
def vec(l):return np.stack([share(M[p][di,l]) for di,p in groups])  # [G,E]
primary=[g for g,(di,p) in enumerate(groups) if dirs[di] in ("zh-my","my-zh")]
def original(k):return {str(l):sorted(sorted(range(E),key=lambda e:(-sum(share(M["prefill"][di,li]+M["decode"][di,li])[e] for di in range(D)),e))[:k]) for li,l in enumerate(layers)}
def metrics(ids):
 ratios={};counts=[];direction={}
 for di,d in enumerate(dirs):
  kept=total=0
  for p in ("prefill","decode"):
   vl=[]
   for li,l in enumerate(layers):
    es=ids[str(l)];v=M[p][di,li];c=C[p][di,li];a=v[es].sum();b=v.sum();vl.append(a/b);kept+=a;total+=b;counts.append(c[es].sum()/c.sum())
   ratios[d+"/"+p]=vl
   direction[d]=kept/total
 vals=[v for vs in ratios.values() for v in vs];g={k:sum(v)/L for k,v in ratios.items()}
 m={"mean_phase_layer_mass":sum(vals)/len(vals),"min_phase_layer_mass":min(vals),"min_group_mean":min(g.values()),"worst_group":min(g,key=g.get),"direction_mass":direction,"group_mean":g}
 pg=[dirs[di]+"/"+ph for di,ph in (groups[j] for j in primary)];m["primary_min_group"]=min(g[k] for k in pg);m["primary_mean_group"]=sum(g[k] for k in pg)/len(pg)
 m["min_primary_cell"]=min(min(ratios[k]) for k in pg)
 m["mask_sha256"]=canon(ids);return m
def load_plan(path,name):
 j=json.loads(path.read_bytes())["plans"][name];ids=j["kept"];need(canon(ids)==j["mask_sha256"],"plan digest "+name);return ids
def shape(ids,k):need(set(ids)==set(map(str,range(1,48))) and all(len(v)==k and v==sorted(set(v)) and all(0<=i<E for i in v) for v in ids.values()),"mask shape");return ids
def guarded(K,extra_plans,primary_slack=0.0,secondary_slack=.005,priority_slack=0.0,robust_objective=False):
 orig=original(K);need(orig==sel["candidates"][str(K)]["kept"],"original replay "+str(K))
 plans={n:shape(load_plan(p,plan),K) for n,(p,plan) in extra_plans.items()}
 def totals(v,ids):return v[:,ids].sum(axis=1)
 V0=np.stack([totals(vec(li),orig[str(l)]) for li,l in enumerate(layers)])
 primary_floor=V0[:,primary].min();global_floor=V0.min();options=[]
 for li,l in enumerate(layers):
  v=vec(li);cands={"original":orig[str(l)],**{n:x[str(l)] for n,x in plans.items()}}
  for w in (1.5,2,3):
   util=sum(v[j]*(w if j in primary else 1) for j in range(G));cands["primary"+str(w)]=sorted(sorted(range(E),key=lambda e:(-util[e],e))[:K])
  seen=set()
  for label,ids in cands.items():
   if tuple(ids) in seen:continue
   seen.add(tuple(ids));vals=totals(v,ids)
   if min(vals)<global_floor-1e-12 or min(vals[primary])<primary_floor-1e-12:continue
   options.append((li,l,label,ids,vals))
 n=len(options);need(n>=L,"candidate availability");V=np.stack([x[4] for x in options])
 A=[];lo=[];hi=[]
 for li in range(L):A.append([float(x[0]==li) for x in options]);lo.append(1);hi.append(1)
 for j in range(G):A.append(V[:,j]);lo.append(float(V0[:,j].sum())-(primary_slack if j in primary else secondary_slack)*L);hi.append(np.inf)
 A.append(V.mean(axis=1));lo.append(float(V0.mean(axis=1).sum())-secondary_slack*.5*L);hi.append(np.inf)
 for d in ("zh-my","my-zh"):
  di=dirs.index(d);vals=[];b=0
  for li,l in enumerate(layers):b+=sum(M[p][di,li][e] for e in orig[str(l)] for p in ("prefill","decode"))
  denom=sum(M[p][di].sum() for p in ("prefill","decode"))
  for _,l,_,ids,_ in options:vals.append(sum(M[p][di,layers.index(l)][e] for e in ids for p in ("prefill","decode"))/denom)
  A.append(vals);lo.append(b/denom-priority_slack);hi.append(np.inf)
 # robust_objective: true max-min on the aggregate group means via auxiliary t:
 #   maximize t + .25*primary_mean, s.t. sum_o V[o,j] x[o] >= t for every group j.
 if robust_objective:
  A2=[list(row)+[0.0] for row in A];lo2=list(lo);hi2=list(hi)
  for j in range(G):A2.append((V[:,j]/L).tolist()+[-1.0]);lo2.append(0.0);hi2.append(np.inf)  # aggregate group MEAN >= t
  c2=np.concatenate([np.zeros(n),[-1.0]])-.25*np.concatenate([V[:,primary].mean(axis=1),[0.0]])
  var=np.concatenate([np.ones(n),[0.0]])
  # Feasibility probe: the all-original selection must satisfy every relative constraint.
  xo=np.array([1.0 if x[2]=="original" else 0.0 for x in options]+[float(min(V0[:,j].sum() for j in range(G))/L)])
  pr=np.asarray(A2)@xo;viol=[(i,pr[i],lo2[i],hi2[i]) for i in range(len(A2)) if pr[i]<lo2[i]-1e-9 or pr[i]>hi2[i]+1e-9]
  need(not viol,"all-original infeasible rows: "+str(viol[:5]))
  res=milp(c=c2,integrality=var,bounds=Bounds(np.zeros(n+1),np.ones(n+1)),constraints=LinearConstraint(np.asarray(A2),np.asarray(lo2),np.asarray(hi2)),options={"time_limit":90.0,"mip_rel_gap":.00005})
  need(res.x is not None and res.status in (0,1),"robust solver: status=%s %s"%(res.status,res.message))
  pr2=np.asarray(A2)@res.x;bad=[(i,float(pr2[i]),float(lo2[i]),float(hi2[i])) for i in range(len(A2)) if pr2[i]<lo2[i]-1e-6 or pr2[i]>hi2[i]+1e-6]
  need(not bad,"robust solution violates rows: "+str(bad[:5]))
  chosen=np.rint(res.x[:n]).astype(int);tval=float(res.x[n]);score=np.concatenate([V[:,primary].mean(axis=1),[0.0]])
 else:
  score=V[:,primary].min(axis=1)+.25*V[:,primary].mean(axis=1)
  res=milp(c=-score,integrality=np.ones(n),bounds=Bounds(np.zeros(n),np.ones(n)),constraints=LinearConstraint(np.asarray(A),np.asarray(lo),np.asarray(hi)),options={"time_limit":60.0,"mip_rel_gap":.00005})
  chosen=np.rint(res.x).astype(int);tval=None
 need(res.x is not None and res.status in (0,1),"no feasible solver result: "+str(res.message))
 need(np.max(np.abs(res.x[:n]-chosen))<1e-5,"integrality")
 chk=np.asarray(A)@chosen;need(np.all(chk>=np.asarray(lo)-1e-8),"solver constraints")
 mask={};decisions=[]
 for x,s in zip(options,chosen):
  if s:
   li,l,label,ids,vals=x;need(str(l) not in mask,"duplicate layer");mask[str(l)]=ids;decisions.append(dict(layer=l,option=label,primary_min=float(vals[primary].min()),original_primary_min=float(V0[li,primary].min())))
 shape(mask,K);return mask,decisions,dict(options=n,status=int(res.status),message=str(res.message),floor_t=tval,objective=float(-res.fun))
report={"status":"R28_CANDIDATE_MASKS_CALIBRATION_PROXY_ONLY","input_sha256":PINS,"numpy":np.__version__,"scipy":__import__("scipy").__version__,"results":{}}
# ---- (1) guarded64 ----
p04=RES/"r19-p04-masks-k64.json"
g64,dec,solver=guarded(64,{"p04-balanced":(p04,"balanced"),"p04-robust":(p04,"robust"),"p04-myanmar2":(p04,"myanmar2")})
for name,ids in [("original64",original(64)),("p04-balanced64",load_plan(p04,"balanced")),("p04-robust64",load_plan(p04,"robust")),("p04-myanmar2-64",load_plan(p04,"myanmar2")),("guarded64",g64)]:report["results"][name]=metrics(ids)
report["guarded64_solver"]=solver;report["guarded64_layer_decisions"]=dec
# guarded64b: same inventory, but allow <=0.5pp on priority groups/directions and <=3pp on secondary
# groups so the solver can lift the two catastrophic original64 decode cells (my-en, zh-en).
g64b,decb,solverb=guarded(64,{"p04-balanced":(p04,"balanced"),"p04-robust":(p04,"robust"),"p04-myanmar2":(p04,"myanmar2")},primary_slack=.005,secondary_slack=.03,priority_slack=.005,robust_objective=True)
report["results"]["guarded64b"]=metrics(g64b);report["guarded64b_solver"]=solverb;report["guarded64b_layer_decisions"]=decb
report["guarded64b_option_use"]={o:sum(1 for x in decb if x["option"]==o) for o in sorted({x["option"] for x in decb})}
report["guarded64b_floor_lift"]=report["results"]["guarded64b"]["min_group_mean"]-report["results"]["original64"]["min_group_mean"]
report["guarded64_option_use"]={o:sum(1 for x in dec if x["option"]==o) for o in sorted({x["option"] for x in dec})}
# ---- (2) swap8-96 ----
g96path=RES/"r20-p12-global-guarded96-mask.json";g96=load_plan(g96path,"global_guarded96");shape(g96,96)
need(canon(g96)=="4589d613512ac0a07f02be500e8b2fabe3f4beb78ddd171e14fd26cd8078960c","guarded96 digest")
attr=json.loads((RES/"r27-actual-route-attribution-v1/actual-route-attribution.json").read_bytes())
base=metrics(g96)
def floors_ok(ids):
 m=metrics(ids)
 return all(m["group_mean"][k]>=base["group_mean"][k]-.005-1e-9 for k in base["group_mean"]) and all(m["direction_mass"][d]>=base["direction_mass"][d]-1e-9 for d in ("zh-my","my-zh")) and m["min_phase_layer_mass"]>=base["min_phase_layer_mass"]-.01-1e-9
swaps=[];swap={l:list(v) for l,v in g96.items()}
for x in attr["top_restore_priority"]:
 l=str(x["layer"]);add=x["restore"];li=layers.index(x["layer"])
 if l in {s["layer"] for s in swaps} or add in swap[l]:continue
 # Removal candidates: retained experts of this layer by ascending calibration mass (all groups, both phases); the attribution pool is only a 6-row trace.
 util=lambda e:sum(share(M[p][di,li])[e] for di in range(D) for p in ("prefill","decode"))
 trial_base={k:list(v) for k,v in swap.items()}
 for rem in sorted(swap[l],key=util):
  trial={k:list(v) for k,v in trial_base.items()};trial[l]=sorted([e for e in trial[l] if e!=rem]+[add])
  if floors_ok(trial):
   swap=trial;swaps.append(dict(layer=l,remove=rem,add=add,priority_lost_mass=x["priority_lost_mass"],mean_lost_mass=x["mean_lost_mass"],direction_lost_mass=x["direction_lost_mass"],removed_calibration_mass=util(rem)));break
 if len(swaps)==8:break
shape(swap,96);need(len(swaps)>=6,"enough distinct-layer swaps")
report["results"]["guarded96"]=base;report["results"]["swap8-96"]=metrics(swap);report["swap8"]=swaps
# Guards: swap8 must not reduce any group mean, zh-my/my-zh direction mass, or weakest cell.
a=report["results"]["guarded96"];b=report["results"]["swap8-96"]
need(floors_ok(swap),"swap8 floors")
for name,ids in (("guarded64",g64),("guarded64b",g64b),("swap8-96",swap)):
 (OUT/("mask-"+name+".json")).write_text(json.dumps(ids,sort_keys=True,separators=(",",":")))
report["candidates"]={n:dict(keep=len(next(iter(ids.values()))),mask_sha256=canon(ids)) for n,ids in (("guarded64",g64),("guarded64b",g64b),("swap8-96",swap))}
report["limitations"]="Routing mass from 144 calibration samples (6 directions x 24); attribution from 6 exposed rows against original96. Proxy only; physical panel translation quality decides."
(OUT/"design-report.json").write_text(json.dumps(report,sort_keys=True,indent=1,allow_nan=False))
print(json.dumps(dict(candidates=report["candidates"],guarded64_option_use=report["guarded64_option_use"],swap8=swaps,summary={n:{k:round(v,4) if isinstance(v,float) else v for k,v in m.items() if k in ("mean_phase_layer_mass","min_group_mean","worst_group","min_primary_cell","primary_mean_group","direction_mass")} for n,m in report["results"].items()}),indent=1))
