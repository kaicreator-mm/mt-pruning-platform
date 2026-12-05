"""I22 actual final readout bridge, CPU-only, no new inference.
Read existing I21 on/off logits and last l_out. Verify actual GGUF head and
RMS norm; compare relative hidden distance with decision-sensitive readout.
Only I21-valid witnesses used for decision conclusions."""
import pathlib as P,json,hashlib,sys,importlib.util
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i21-trajectory-bridge-v1";O=D/"i22-readout-bridge-v1"
s=importlib.util.spec_from_file_location("bridge",D/"i21-trajectory-bridge.py");m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.sha(D/"i21-trajectory-bridge.py")=="459e27fd772ddbdc193398ae01adb26c9abef0054a9a02307abaa12900cf4f41"
r=m.rd(I/"result.json","70eff2bb97bd1de367e676e5b0f46b488349568a5a1e10feddefeb69a49bd82f")
p=m.rd(I/"plan.json",r["plan_sha256"])
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
paths={"fusion":D/"anchor-fusion-v1/k64-q4mp.gguf","three":D/"i19-three-layer-k64-v1/k64-q4mp.gguf","teacher":R/"r30-fast-teacher-v1/k128-q4_k_m.gguf"}
heads={};traces={}
for a,f in paths.items():
 assert m.sha(f)==p["model_hashes"][a]
 reader=gguf.GGUFReader(f);t={v.name:v for v in reader.tensors}
 assert not any(n.startswith("output.") and n!="output.weight" for n in t)
 h=t["output.weight"];norm=t["output_norm.weight"]
 assert tuple(h.shape)==(2048,120832) and tuple(norm.shape)==(2048,)
 eps=float(reader.fields["hy_v3.attention.layer_norm_rms_epsilon"].parts[-1][0]);assert abs(eps-1e-5)<1e-9
 heads[a]=dict(reader=reader,h=h,norm=norm,eps=eps,head_sha256=hashlib.sha256(h.data.tobytes()).hexdigest(),norm_sha256=hashlib.sha256(norm.data.tobytes()).hexdigest())
 for i,q in enumerate(p["rows"]):
  f=I/a/f"{i}-1.bin";assert m.sha(f)==r["files"][str(f.relative_to(I))]
  v,z=m.last(f,len(q["prompt"]),len(q["common"]),128 if a=="teacher" else 64,1)
  x=z["l_out-47"];assert x.shape==(2048,) and np.isfinite(x).all()
  n=x/np.sqrt(np.mean(x*x)+eps)*norm.data
  traces[a,i]=dict(raw=x,normed=n,actual=v)
# Full 120832 vocabulary projection; shared-head cache only by exact hash.
# Approximation: original ggml quantized matrix-vector kernel may quantize
# activation. Verify all three arms against actually captured on logits.
cache={};pred={}
for a,h in heads.items():
 key=h["head_sha256"]
 if key not in cache:
  arms=[b for b,v in heads.items() if v["head_sha256"]==key]
  index=[(b,i) for b in arms for i in range(len(p["rows"]))];X=np.stack([traces[b,i]["normed"] for b,i in index]).astype(np.float32)
  Y=np.empty((len(index),120832),dtype=np.float32)
  for start in range(0,120832,2048):
   W=gguf.quants.dequantize(h["h"].data[start:start+2048],h["h"].tensor_type).astype(np.float32,copy=False)
   assert W.shape==(min(2048,120832-start),2048) and np.isfinite(W).all()
   Y[:,start:start+len(W)]=X@W.T
  for j,k in enumerate(index):pred[k]=Y[j].astype(np.float64)
  cache[key]=True
 print("HEAD",a,h["head_sha256"],flush=True)
rows=[]
for i,q in enumerate(p["rows"]):
 ids=[q["fusion_token"],q["three_token"]];bridge={}
 for a in paths:
  v=traces[a,i]["actual"];y=pred[a,i]
  margin=float(v[ids[0]]-v[ids[1]]);approx=float(y[ids[0]]-y[ids[1]])
  bridge[a]=dict(actual_margin=margin,projected_margin=approx,abs_margin_error=abs(approx-margin),kl=m.kl(v,y),argmax_match=int(v.argmax())==int(y.argmax()),logit_rmse=float(np.sqrt(np.mean((v-y)**2))))
 # Frozen readout gate: KL <= .01, pair margin error <= .25, argmax exact.
 valid=r["rows"][i]["witness_gate"] and all(b["kl"]<=.01 and b["abs_margin_error"]<=.25 and b["argmax_match"] for b in bridge.values())
 pair_error={a:abs(bridge[a]["projected_margin"]-bridge["teacher"]["projected_margin"]) for a in ("fusion","three")}
 norm_dist={a:m.rel(traces["teacher",i]["normed"],traces[a,i]["normed"]) for a in ("fusion","three")}
 rows.append(dict(id=q["id"],kind=q["kind"],i21_valid=r["rows"][i]["witness_gate"],readout_gate=valid,bridge=bridge,pair_error=pair_error,norm_dist=norm_dist,raw_dist={a:m.rel(traces["teacher",i]["raw"],traces[a,i]["raw"]) for a in ("fusion","three")},actual_teacher_kl=r["rows"][i]["teacher_kl"]))
out=dict(status="ACTUAL_I22_FINAL_READOUT_BRIDGE",prior_sha256=m.sha(I/"result.json"),heads={a:{k:v for k,v in h.items() if k not in ("reader","h","norm")} for a,h in heads.items()},rows=rows,valid_count=sum(r["readout_gate"] for r in rows),limits="Six posthoc native diagnostic cases, five I21-valid. CPU FP32 dequantized reference may differ from real quantized matvec. Teacher token preference is not human gold; no causal attribution, new mask, training or quality claim. Readout gate fixed before execution.")
O.mkdir(mode=0o700)
print("RESULT",m.put(O/"result.json",out),json.dumps(out),flush=True)
