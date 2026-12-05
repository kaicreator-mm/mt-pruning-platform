"""I17 fixed-total per-layer expert capacity proxy.
Only 128 historical TRAIN sources, split 48/16 per direction by fixed hash.
Exact causal prefix dedup; no dev/native content used to select masks.
Router mass is not functional output or translation quality."""
import pathlib as P,hashlib,json,struct,sys,importlib.util
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";A=D/"ngram-fusion-structure-v1";O=D/"i17-layer-capacity-v1"
s=importlib.util.spec_from_file_location("route",D/"i11-task-route.py");m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.sha(D/"i11-task-route.py")=="5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633"
p=m.rd(A/"plan.json","f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87")
c=m.rd(A/"capture-complete.json","ea20bd1502fe6ebbd9e0e4b0592f189eb4b3afd6ef2d56055e7cef34acf5b6b2")
assert c["plan_sha256"]==m.sha(A/"plan.json") and c["model_sha256"]==p["model_sha256"]==m.MODELS["AF"][0]
mask=m.rd(R/"r28-mask-design/out/mask-robust64.json","b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3");mask=mask.get("kept") or mask
assert all(len(mask[str(l)])==64 for l in range(1,48))
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
teacher=R/"r30-fast-teacher-v1/k128-q4_k_m.gguf";assert m.sha(teacher)==m.MODELS["teacher"][0]
ts={t.name:t for t in gguf.GGUFReader(teacher).tensors}
train=[(i,q) for i,q in enumerate(p["rows"]) if q["split"]=="fit"];assert len(train)==128
split={}
for d in ("zh-my","my-zh"):
 ids=sorted({q["group"] for _,q in train if q["direction"]==d},key=lambda x:hashlib.sha256(("i17-capacity-127:"+x).encode()).hexdigest())
 assert len(ids)==64
 for i,x in enumerate(ids):assert x not in split;split[x]="fit" if i<48 else "holdout"
# Parse only last prompt position and first eight forced target states.
# Keep prefix identity even if same source appears twice. Dedup before fitting.
rows=[];files={};seen={};duplicates=[]
for i,q in sorted(train,key=lambda iq:(split[iq[1]["group"]]!="fit",iq[1]["id"])):
 f=A/"fusion"/f"{i}-1.bin";key=str(f.relative_to(D));h=m.sha(f);assert h==c["files"][key]["sha256"];files[key]=h
 b=f.read_bytes();n=len(q["prompt_ids"]);prefix=q["prefix"];assert struct.unpack_from("<6i",b)==(0x52333231,120832,n,n+len(prefix),64,1)
 off=24;pos=0;count=0
 while True:
  a,=struct.unpack_from("<i",b,off);off+=4
  if a==-1:break
  k,nt=struct.unpack_from("<2i",b,off);off+=8;assert a==pos and nt==378 and k==(min(32,n-pos) if pos<n else 1);pos+=k;off+=120832*4
  wanted=pos>=n
  z={}
  for _ in range(nt):
   ln,=struct.unpack_from("<i",b,off);off+=4;tag=b[off:off+ln].decode("ascii");off+=ln;cnt,=struct.unpack_from("<i",b,off);off+=4
   if wanted and tag.startswith(("ffn_norm-","ffn_moe_topk-","ffn_moe_weights_scaled-")):z[tag]=np.frombuffer(b,dtype="<f4",count=cnt,offset=off).copy()
   off+=4*cnt
  if wanted:
   assert len(z)==142;count+=1
   identity=hashlib.sha256(np.asarray(q["prompt_ids"]+prefix[:pos-n],dtype="<i4").tobytes()).hexdigest()
   if identity in seen:duplicates.append(dict(id=q["id"],group=q["group"],split=split[q["group"]],step=pos-n,prior=seen[identity]));continue
   seen[identity]=q["id"];rows.append(dict(id=q["id"],group=q["group"],direction=q["direction"],split=split[q["group"]],step=pos-n,z=z))
 assert count==len(prefix)+1 and off==len(b) and pos==n+len(prefix)
assert len({r["group"] for r in rows if r["split"]=="fit"})==96 and len({r["group"] for r in rows if r["split"]=="holdout"})==32
N=len(rows);fit=np.array([i for i,r in enumerate(rows) if r["split"]=="fit"]);hold=np.array([i for i,r in enumerate(rows) if r["split"]=="holdout"])
counts={g:sum(r["group"]==g for r in rows) for g in split}
weight=np.array([1/counts[r["group"]] for r in rows]);importance={};routes={};bridge=[];hashes={}
for l in range(1,48):
 k=str(l);pre=f"blk.{l}.";w=ts[pre+"ffn_gate_inp.weight"].data;bias=ts[pre+"exp_probs_b"].data
 assert w.shape==(128,2048) and bias.shape==(128,)
 for tag,x in (("router",w),("bias",bias)):hashes[f"{l}/{tag}"]=hashlib.sha256(x.tobytes()).hexdigest()
 X=np.stack([r["z"]["ffn_norm-"+k] for r in rows]);prob=1/(1+np.exp(-np.clip(X@w.T,-80,80)));score=prob+bias
 ids=np.argsort(-score,axis=1,kind="stable")[:,:8];v=np.take_along_axis(prob,ids,axis=1);v=v/v.sum(1,keepdims=True)
 kept=np.array(mask[k]);restricted=kept[np.argsort(-score[:,kept],axis=1,kind="stable")[:,:8]]
 actual=kept[np.stack([r["z"]["ffn_moe_topk-"+k] for r in rows]).astype(int)]
 match=np.all(np.sort(restricted,axis=1)==np.sort(actual,axis=1),axis=1)
 aw=np.stack([r["z"]["ffn_moe_weights_scaled-"+k] for r in rows]);reweight=np.take_along_axis(prob,actual,axis=1);reweight=reweight/reweight.sum(1,keepdims=True)*2.826
 bridge.append(dict(layer=l,n=N,route_set_match=int(match.sum()),weight_max_abs=float(np.max(np.abs(reweight-aw)))))
 mass=np.zeros((N,128),dtype=np.float64);np.put_along_axis(mass,ids,v,axis=1)
 importance[l]=(mass[fit]*weight[fit,None]).sum(0)/96
 routes[l]=mass
 print("LAYER",l,"bridge",int(match.sum()),N,flush=True)
# Fixed equal source count per direction; nested ranking separates selection and capacity.
rank={l:sorted(range(128),key=lambda e:(-importance[l][e],e)) for l in importance}
width={l:48 for l in rank};budget=47*64
# Linear additive mass proxy; next block nonincreasing by construction.
while sum(width.values())<budget:
 l=max((l for l in rank if width[l]<80),key=lambda l:(sum(importance[l][e] for e in rank[l][width[l]:width[l]+8]),-l))
 width[l]+=8
assert sum(width.values())==budget
masks={"incumbent":{l:mask[str(l)] for l in rank},"uniform":{l:rank[l][:64] for l in rank},"variable":{l:rank[l][:width[l]] for l in rank}}
scores={}
for mode,mm in masks.items():
 z=np.column_stack([routes[l][:,mm[l]].sum(1) for l in rank]);scores[mode]=z
summary={};by_source=[]
for g in split:
 i=np.array([i for i,r in enumerate(rows) if r["group"]==g]);d=rows[i[0]]["direction"];q=dict(group=g,split=split[g],direction=d,n=len(i),modes={mode:float(z[i].mean()) for mode,z in scores.items()},layers={mode:z[i].mean(0).tolist() for mode,z in scores.items()})
 by_source.append(q)
for splitname in ("fit","holdout"):
 for d in ("zh-my","my-zh"):
  z=[r for r in by_source if r["split"]==splitname and r["direction"]==d];assert len(z)==(48 if splitname=="fit" else 16)
  summary[f"{splitname}/{d}"]={mode:float(np.mean([r["modes"][mode] for r in z])) for mode in masks}
  summary[f"{splitname}/{d}"]["var_minus_uniform"]=summary[f"{splitname}/{d}"]["variable"]-summary[f"{splitname}/{d}"]["uniform"]
  summary[f"{splitname}/{d}"]["var_minus_incumbent"]=summary[f"{splitname}/{d}"]["variable"]-summary[f"{splitname}/{d}"]["incumbent"]
gate=all(x["route_set_match"]==N and x["weight_max_abs"]<=.005 for x in bridge)
# Require allocation-specific absolute gain >=1pp in both directions, and
# no degradation against actual incumbent. No reranking after holdout.
admit=gate and all(summary[f"holdout/{d}"]["var_minus_uniform"]>=.01 and summary[f"holdout/{d}"]["var_minus_incumbent"]>=0 for d in ("zh-my","my-zh"))
out=dict(status="ACTUAL_I17_FIXED_TOTAL_CAPACITY_PROXY",files=files,router_hashes=hashes,split=split,duplicates=duplicates,positions=N,fit_positions=len(fit),holdout_positions=len(hold),bridge=bridge,bridge_gate=gate,width=width,budget=budget,masks=masks,summary=summary,by_source=by_source,proxy_gate=admit,limits="128 historical TRAIN sources only, source and exact causal-prefix split, fixed forced continuation states. Teacher full route recomputed on incumbent Fusion hidden; normalized top8 mass coverage is additive proxy, not actual FFN outputs or causal quality. New masks need independent local functional and runtime verification. Existing HYV3 loader uses global n_expert; variable width not deployable without graph/metadata changes or padding. No model mutation.")
O.mkdir(mode=0o700);print("RESULT",m.put(O/"result.json",out),json.dumps(dict(bridge_gate=gate,proxy_gate=admit,summary=summary,width=width,positions=N,duplicates=len(duplicates))),flush=True)
