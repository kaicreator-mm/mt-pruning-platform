"""Single candidate L43:E122 same-hidden expert substitution.
CPU-only GGUF dequantized reference. Fixed teacher route evaluated on actual
student hidden, not a teacher forward on that hidden. Not a production mask."""
import importlib.util,sys,json,hashlib,pathlib as P
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i11-task-route-v1"
spec=importlib.util.spec_from_file_location("route",D/"i11-task-route.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert m.sha(D/"i11-task-route.py")=="5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633"
r=m.rd(O/"result.json","62b2286021fbd89ca570fb2982b55f8dd1dd70dcde576b35a93ff362cffed40a")
p=m.rd(O/"plan.json",r["plan_sha256"])
mask=m.rd(R/"r28-mask-design/out/mask-robust64.json","b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3");mask=(mask.get("kept") or mask)["43"]
assert 122 not in mask
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
paths={"teacher":R/"r30-fast-teacher-v1/k128-q4_k_m.gguf","AF":D/"anchor-fusion-v1/k64-q4mp.gguf"}
for a,f in paths.items():assert m.sha(f)==m.MODELS[a][0]
readers={a:gguf.GGUFReader(f) for a,f in paths.items()}
tensors={a:{t.name:t for t in v.tensors} for a,v in readers.items()}
used={}
def expert(a,e,x):
 i=e if a=="teacher" else mask.index(e)
 w=[]
 for tag,shape in (("gate",(768,2048)),("up",(768,2048)),("down",(2048,768))):
  t=tensors[a][f"blk.43.ffn_{tag}_exps.weight"];raw=t.data[i];key=f"{a}/{e}/{tag}"
  h=hashlib.sha256(raw.tobytes()).hexdigest()
  if key in used:assert used[key]==h
  used[key]=h
  z=gguf.quants.dequantize(raw,t.tensor_type).astype(np.float32,copy=False);assert z.shape==shape and np.isfinite(z).all()
  w.append(z)
 g=w[0]@x;u=w[1]@x;y=w[2]@((g/(1+np.exp(-np.clip(g,-80,80))))*u)
 assert np.isfinite(y).all();return y.astype(np.float64)
def route(t,a):
 ids=list(map(int,t["ffn_moe_topk-43"]));ids=ids if a=="teacher" else [mask[i] for i in ids]
 weights=t["ffn_moe_weights_scaled-43"];assert len(set(ids))==8 and np.isclose(sum(weights),2.826,atol=1e-4)
 return ids,weights
def rel(target,other):return float(np.linalg.norm(target-other)/max(np.linalg.norm(target),1e-30))
rows=[]
for j,q in enumerate(p["rows"]):
 states={}
 for a,(_,width) in m.MODELS.items():
  f=O/a/f"{j}-1.bin";assert m.sha(f)==r["files"][str(f.relative_to(O))]
  states[a]=m.trace(f,len(q["prompt"]),len(q["prompt"])+1,width,1)[-1][2]
 t,s=states["teacher"],states["AF"];h=s["ffn_norm-43"].astype(np.float32);ht=t["ffn_norm-43"].astype(np.float32)
 ti,tw=route(t,"teacher");si,sw=route(s,"AF")
 # Validate local reconstruction on both actual hidden states, not cross-state.
 tr=sum(w*expert("teacher",e,ht) for e,w in zip(ti,tw));sv=[expert("AF",e,h) for e in si];sr=sum(w*y for w,y in zip(sw,sv))
 er_t=rel(t["ffn_moe_out-43"],tr);er_s=rel(s["ffn_moe_out-43"],sr)
 # Fixed teacher route (including its observed weights) projected to student h.
 ref=sum(w*expert("teacher",e,h) for e,w in zip(ti,tw))
 # Preserve exactly 8 terms and sum of weights: replace weakest selected term.
 k=min(range(8),key=lambda i:(sw[i],si[i]))
 swapped=sr+sw[k]*(expert("teacher",122,h)-sv[k])
 base,after=rel(ref,sr),rel(ref,swapped)
 rows.append(dict(id=q["id"],kind=q["kind"],teacher_selected_122=122 in ti,replaced_original_expert=si[k],replaced_weight=float(sw[k]),teacher_reconstruction_rel=er_t,student_reconstruction_rel=er_s,baseline_fixed_teacher_route_rel=base,swap_rel=after,delta=after-base,reference_norm=float(np.linalg.norm(ref)),swap_norm=float(np.linalg.norm(swapped-sr))))
 print("ROW",json.dumps(rows[-1]),flush=True)
# Frozen diagnostic gate: approximate dequantized CPU reconstruction within 0.15
# both arms for all four paths, both candidate witnesses improve, controls not
# harmed by >0.05 absolute relative error. This is NOT translation admission.
ok=all(max(x["teacher_reconstruction_rel"],x["student_reconstruction_rel"])<=.15 for x in rows)
target=[x for x in rows if x["teacher_selected_122"]];control=[x for x in rows if not x["teacher_selected_122"]]
assert len(target)==len(control)==2
admit=ok and all(x["delta"]<0 for x in target) and all(x["delta"]<=.05 for x in control)
out=dict(status="ACTUAL_I11_L43_SAME_HIDDEN_DIAGNOSTIC",source_result_sha256=m.sha(O/"result.json"),candidate="L43:original122",rows=rows,raw_expert_hashes=used,reconstruction_gate=ok,local_screen_pass=admit,limits="CPU FP32 dequant approximates actual kernels, fixed teacher routing on actual student h is an oracle reference. Teacher Q4 vs student MP precision confounds. Two target/two control paths selected from training, not independent. No runtime intervention, new mask, or translation quality claim.")
print("RESULT",m.put(O/"l43-same-hidden-result.json",out),json.dumps({k:out[k] for k in ("reconstruction_gate","local_screen_pass")}),flush=True)
