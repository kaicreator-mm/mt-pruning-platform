"""I18 bounded same-state functional check of I17 uniform reselection.
Three layers selected by fit-only routing-mass gain, one per depth band.
Reuse holdout TRAIN final prompt and first eight forced continuation states.
No mask training or deployment, no use of native/dev."""
import pathlib as P,hashlib,json,struct,sys,importlib.util
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";A=D/"ngram-fusion-structure-v1";O=D/"i18-uniform-function-v1";I=D/"i17-layer-capacity-v1"
s=importlib.util.spec_from_file_location("route",D/"i11-task-route.py");m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.sha(D/"i11-task-route.py")=="5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633"
p=m.rd(A/"plan.json","f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87")
c=m.rd(A/"capture-complete.json","ea20bd1502fe6ebbd9e0e4b0592f189eb4b3afd6ef2d56055e7cef34acf5b6b2")
prior=m.rd(I/"result.json","67b9935e7b9e7db9f0aab59e4a9124b118cef4d70d3aa02351c29963dbfd75de");assert prior["bridge_gate"] and not prior["proxy_gate"]
fit=[r for r in prior["by_source"] if r["split"]=="fit"];assert len(fit)==96
gain=lambda l:float(np.mean([r["layers"]["uniform"][l-1]-r["layers"]["incumbent"][l-1] for r in fit]))
layers=[max(b,key=lambda l:(gain(l),-l)) for b in (range(1,16),range(16,33),range(33,48))];assert layers==[11,32,41]
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
paths={"teacher":R/"r30-fast-teacher-v1/k128-q4_k_m.gguf","AF":D/"anchor-fusion-v1/k64-q4mp.gguf"}
for a,f in paths.items():assert m.sha(f)==m.MODELS[a][0]
readers={a:gguf.GGUFReader(f) for a,f in paths.items()};ts={a:{t.name:t for t in z.tensors} for a,z in readers.items()}
rows=[];files={}
for i,q in enumerate(p["rows"]):
 if q["split"]!="fit" or prior["split"][q["group"]]!="holdout":continue
 f=A/"fusion"/f"{i}-1.bin";key=str(f.relative_to(D));h=m.sha(f);assert h==prior["files"][key]==c["files"][key]["sha256"];files[key]=h
 b=f.read_bytes();n=len(q["prompt_ids"]);prefix=q["prefix"];assert struct.unpack_from("<6i",b)==(0x52333231,120832,n,n+len(prefix),64,1)
 off=24;pos=0
 while True:
  a,=struct.unpack_from("<i",b,off);off+=4
  if a==-1:break
  k,nt=struct.unpack_from("<2i",b,off);off+=8;assert a==pos and nt==378 and k==(min(32,n-pos) if pos<n else 1);pos+=k;off+=120832*4;z={}
  for _ in range(nt):
   ln,=struct.unpack_from("<i",b,off);off+=4;tag=b[off:off+ln].decode("ascii");off+=ln;cnt,=struct.unpack_from("<i",b,off);off+=4
   if pos>=n and tag in {f"{t}-{l}" for l in layers for t in ("ffn_norm","ffn_moe_out","ffn_moe_topk","ffn_moe_weights_scaled")}:z[tag]=np.frombuffer(b,dtype="<f4",count=cnt,offset=off).copy()
   off+=4*cnt
  if pos>=n:
   assert len(z)==12;rows.append(dict(id=q["id"],group=q["group"],direction=q["direction"],step=pos-n,z=z))
 assert pos==n+len(prefix) and off==len(b)
assert len(rows)==288 and len(files)==32
used={};results=[];summary={}
def raw(a,n,i=None):
 t=ts[a][n];v=t.data if i is None else t.data[i];key=f"{a}/{n}/{i}";h=hashlib.sha256(v.tobytes()).hexdigest()
 if key in used:assert used[key]==h
 used[key]=h
 x=gguf.quants.dequantize(v,t.tensor_type).astype(np.float32,copy=False);assert np.isfinite(x).all();return x
def rel(x,y):return float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30))
for l in layers:
 k=str(l);pre=f"blk.{l}.";base=prior["masks"]["incumbent"][k];cand=prior["masks"]["uniform"][k];assert len(base)==len(cand)==64
 W=raw("teacher",pre+"ffn_gate_inp.weight");B=raw("teacher",pre+"exp_probs_b")
 X=np.stack([r["z"]["ffn_norm-"+k] for r in rows]);prob=1/(1+np.exp(-np.clip(X@W.T,-80,80)));score=prob+B
 def route(allowed):
  a=np.array(allowed);ids=a[np.argsort(-score[:,a],axis=1,kind="stable")[:,:8]];w=np.take_along_axis(prob,ids,axis=1);return ids,w/w.sum(1,keepdims=True)*2.826
 ti,tw=route(range(128));bi,bw=route(base);ci,cw=route(cand)
 actual=np.array(base)[np.stack([r["z"]["ffn_moe_topk-"+k] for r in rows]).astype(int)];aw=np.stack([r["z"]["ffn_moe_weights_scaled-"+k] for r in rows])
 assert np.array_equal(np.sort(actual,axis=1),np.sort(bi,axis=1))
 T=np.zeros((len(rows),2048),dtype=np.float64);C=np.zeros_like(T);A0=np.zeros_like(T)
 for a,rr in (("teacher",[(ti,tw,T),(ci,cw,C)]),("AF",[(actual,aw,A0)])):
  for e in sorted({int(e) for ids,_,_ in rr for e in ids.ravel()}):
   ix=np.where(np.any(np.column_stack([ids==e for ids,_,_ in rr]),axis=1))[0];local=e if a=="teacher" else base.index(e);mat=[]
   for tag,shape in (("gate",(768,2048)),("up",(768,2048)),("down",(2048,768))):
    w=raw(a,pre+f"ffn_{tag}_exps.weight",local);assert w.shape==shape;mat.append(w)
   xx=X[ix];G=xx@mat[0].T;U=xx@mat[1].T;Y=((G/(1+np.exp(-np.clip(G,-80,80))))*U)@mat[2].T
   assert np.isfinite(Y).all()
   for ids,w,out in rr:out[ix]+=Y*((w[ix]*(ids[ix]==e)).sum(1)[:,None])
 for i,r in enumerate(rows):
  obs=r["z"]["ffn_moe_out-"+k];base_error=rel(T[i],A0[i]);cand_error=rel(T[i],C[i])
  results.append(dict(id=r["id"],group=r["group"],direction=r["direction"],step=r["step"],layer=l,reconstruction=rel(obs,A0[i]),incumbent_error=base_error,candidate_error=cand_error,delta=cand_error-base_error))
 for d in ("zh-my","my-zh"):
  z=[r for r in results if r["layer"]==l and r["direction"]==d];by=[]
  for g in sorted({r["group"] for r in z}):
   a=[r for r in z if r["group"]==g];by.append(dict(group=g,base=float(np.mean([r["incumbent_error"] for r in a])),candidate=float(np.mean([r["candidate_error"] for r in a]))))
  assert len(by)==16
  summary[f"{l}/{d}"]=dict(base=float(np.mean([r["base"] for r in by])),candidate=float(np.mean([r["candidate"] for r in by])),improved=sum(r["candidate"]<r["base"] for r in by),by_source=by)
 print("LAYER",l,flush=True)
bridge=all(r["reconstruction"]<=.15 for r in results)
# Bounded functional proxy admission: >=10% relative error reduction and >=12/16
# sources improved in every layer/direction. No extra layer search if failed.
admit=bridge and all(r["candidate"]<=.9*r["base"] and r["improved"]>=12 for r in summary.values())
out=dict(status="ACTUAL_I18_UNIFORM_SAME_STATE_FUNCTIONAL_SCREEN",prior_sha256=m.sha(I/"result.json"),layers=layers,files=files,weight_hashes=used,rows=results,summary=summary,reconstruction_gate=bridge,functional_screen_pass=admit,limits="32 historical TRAIN holdout sources for I17, I18 layer selection fit only. Same actual incumbent hidden, full teacher and candidate teacher GGUF expert outputs; actual Fusion route reconstruction. Candidate not deployed, downstream hidden/logits and quality untested. Quantization/runtime differences remain; no global mask promotion.")
O.mkdir(mode=0o700);print("RESULT",m.put(O/"result.json",out),json.dumps(dict(reconstruction_gate=bridge,functional_screen_pass=admit,summary={k:{a:b for a,b in v.items() if a!="by_source"} for k,v in summary.items()},weights=len(used))),flush=True)
