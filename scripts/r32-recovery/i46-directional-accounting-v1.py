"""I46 directional accounting of actual I45 residuals, not causal attribution.
Final RMS/head pair readout is checked against captured on logits.
Earlier projections use the frozen context final RMS denominator; they
are an additive accounting coordinate, NOT intermediate model predictions.
"""
import pathlib as P,sys,json,hashlib,importlib.util,math
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i45-semantic-propagation-v1";O=D/"i46-directional-accounting-v1"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_bytes())
def accounting(xs,ys,moe_x,moe_y,head,norm,eps):
 """Exact algebra for a fixed pair of output rows; other residual is remainder."""
 assert xs.shape==ys.shape==(48,2048) and moe_x.shape==moe_y.shape==(47,2048)
 a,b=xs[-1],ys[-1];da=float(np.sqrt(np.mean(a*a)+eps));db=float(np.sqrt(np.mean(b*b)+eps))
 g=head*norm
 project=lambda x:float(np.dot(g,x)/da)
 delta=ys-xs
 layers=[dict(layer=0,residual=project(delta[0]),moe=None,other=None)]
 for l in range(1,48):
  inc=delta[l]-delta[l-1];m=moe_y[l-1]-moe_x[l-1]
  layers.append(dict(layer=l,residual=project(inc),moe=project(m),other=project(inc-m)))
 direct_a=project(a);direct_b=float(np.dot(g,b)/db)
 norm_change=float(np.dot(g,b)*(1/db-1/da))
 total=math.fsum(z["residual"] for z in layers)
 assert math.isclose(total,project(delta[-1]),abs_tol=1e-9)
 assert math.isclose(total+norm_change,direct_b-direct_a,abs_tol=1e-9)
 assert all(math.isclose(z["moe"]+z["other"],z["residual"],abs_tol=1e-9) for z in layers[1:])
 return dict(context_margin=direct_a,paraphrase_margin=direct_b,interaction=direct_b-direct_a,normalization_term=norm_change,residual_total=total,layers=layers,context_rms=da,paraphrase_rms=db)
def main():
 f=D/"i45-semantic-propagation-analyze-v1.py";assert sha(f)=="232ad522dc6e46a362f411ec9c5d3bcd5fd9da499d49200786d559fdd82dc7f5"
 spec=importlib.util.spec_from_file_location("capture",f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 p=rd(I/"plan.json","3d79fd7900ce8015174a8ceed2cacf8dd6ed0ee1e81c9971b8455b66c2bd4e63")
 r=rd(I/"result.json","df6e1291e4d1ef694bf64fb8a2a95e05fafe8d9935d98d16b06f96d226a3604e")
 assert len(r["files"])==16 and all(sha(I/k)==v for k,v in r["files"].items())
 sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
 models={"teacher":(R/"r30-fast-teacher-v1/k128-q4_k_m.gguf","5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619",128),"fusion":(D/"anchor-fusion-v1/k64-q4mp.gguf","a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170",64)}
 rows=[];heads={}
 for arm,(model,h,w) in models.items():
  assert sha(model)==h
  reader=gguf.GGUFReader(model);ts={v.name:v for v in reader.tensors}
  assert not any(n.startswith("output.") and n!="output.weight" for n in ts)
  head=ts["output.weight"];nt=ts["output_norm.weight"];assert tuple(head.shape)==(2048,120832) and tuple(nt.shape)==(2048,)
  eps=float(reader.fields["hy_v3.attention.layer_norm_rms_epsilon"].parts[-1][0]);assert abs(eps-1e-5)<1e-9
  norm=np.asarray(nt.data,dtype=np.float64);assert norm.shape==(2048,) and np.isfinite(norm).all()
  heads[arm]=dict(model_sha256=h,norm_sha256=hashlib.sha256(nt.data.tobytes()).hexdigest(),eps=eps,pair_hashes={})
  for i,pair in enumerate(r["pairs"]):
   if not pair["arms"][arm]["valid"]:
    rows.append(dict(id=pair["id"],arm=arm,observer_valid=False,readout_valid=False));continue
   qs=p["witnesses"][2*i:2*i+2];assert qs[0]["id"]==qs[1]["id"]==pair["id"] and qs[0]["correct"]==qs[1]["correct"] and qs[0]["contrast"]==qs[1]["contrast"]
   ids=[qs[0]["correct"],qs[0]["contrast"]];raw=head.data[ids];ww=gguf.quants.dequantize(raw,head.tensor_type).astype(np.float64);assert ww.shape==(2,2048) and np.isfinite(ww).all()
   heads[arm]["pair_hashes"][pair["id"]]=hashlib.sha256(raw.tobytes()).hexdigest()
   x=[];moe=[];actual=[]
   for j,q in enumerate(qs):
    n=len(q["prompt"]);z,t=m.state(I/arm/f"{2*i+j}-1.bin",n,n+len(q["forced"]),w,1,q["decision_pos"])
    x.append(np.stack([t[f"l_out-{l}"] for l in range(48)]))
    moe.append(np.stack([t[f"ffn_moe_out-{l}"] for l in range(1,48)]))
    actual.append(float(z[ids[0]]-z[ids[1]]))
   a=accounting(*x,*moe,ww[0]-ww[1],norm,eps)
   err=[abs(a["context_margin"]-actual[0]),abs(a["paraphrase_margin"]-actual[1])]
   valid=max(err)<=.25
   rows.append(dict(id=pair["id"],arm=arm,role=pair["role"],observer_valid=True,readout_valid=valid,actual_on_margins=actual,pair_margin_errors=err,accounting=a if valid else None))
 assert len(rows)==8
 O.mkdir(mode=0o700)
 out=dict(status="ACTUAL_I46_DIRECTIONAL_RESIDUAL_ACCOUNTING",rows=rows,heads=heads,source_sha256=sha(I/"result.json"),verified_raw_files=16,limits="Pair-only CPU dequantized head readout; no full-vocabulary argmax bridge. Frozen final context RMS coordinate for earlier residual increments; exact algebra, not actual intermediate logits, gradient, intervention or attention causality. Other residual includes all non-MoE remainder. Exposed cases, source length/position differences, teacher forced student prefix.")
 f=O/"result.json"
 with f.open("x") as g:json.dump(out,g,sort_keys=True,allow_nan=False)
 print("RESULT",sha(f),flush=True)
 for r in rows:
  if not r["readout_valid"]:print(json.dumps(r),flush=True);continue
  a=r["accounting"];print(json.dumps(dict(id=r["id"],arm=r["arm"],errors=r["pair_margin_errors"],interaction=a["interaction"],normalization_term=a["normalization_term"],residual_total=a["residual_total"],top_layers=sorted(a["layers"],key=lambda z:-abs(z["residual"]))[:6],bands=[dict(lo=l,hi=h,residual=math.fsum(z["residual"] for z in a["layers"] if l<=z["layer"]<=h)) for l,h in ((0,9),(10,19),(20,29),(30,39),(40,47))])),flush=True)
if __name__=="__main__":main()
