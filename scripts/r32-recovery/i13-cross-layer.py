"""I13: one frozen pair, 2x2 factorial with shared observer.
Reuse historical I12 off and B witnesses; not a new quality panel."""
import pathlib as P,json,hashlib,sys,struct,importlib.util
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i11-task-route-v1";J=D/"i12-expert-swap-v1";O=D/"i13-cross-layer-v1"
s=importlib.util.spec_from_file_location("route",D/"i11-task-route.py");m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.sha(D/"i11-task-route.py")=="5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633"
def prepare():
 p=m.rd(J/"plan.json","79ca1ae852ba30cfcd74e9723d3aace60ffb1c178df1844032fba8ccc364193c")
 r=m.rd(J/"result.json","82f8f2a4d916fd7ee73e689cb6ce03e72f08c7619fac5ff1887dfb838ab595c8");assert r["witness_gate"] and not r["margin_gate"]
 t=m.rd(I/"result.json","62b2286021fbd89ca570fb2982b55f8dd1dd70dcde576b35a93ff362cffed40a")
 ids={q["id"] for q in p["rows"][:2]}
 for l,e in ((40,114),(43,122)):
  assert {q["id"] for q in t["first_divergence"] if q["layer"]==l and any(x["expert"]==e for x in q["removed"])}==ids
 mask=m.rd(R/"r28-mask-design/out/mask-robust64.json","b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3");keep=(mask.get("kept") or mask)["40"];assert 114 not in keep
 assert m.sha(J/"expert.bin")==p["expert_sha256"] and m.sha(J/"inputs.txt")==p["input_sha256"]
 model=R/"r30-fast-teacher-v1/k128-q4_k_m.gguf";assert m.sha(model)==m.MODELS["teacher"][0]
 sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
 reader=gguf.GGUFReader(model);ts={q.name:q for q in reader.tensors};O.mkdir(mode=0o700);hashes={}
 with (O/"expert40.bin").open("xb") as f:
  f.write(struct.pack("<67i",0x49313231,40,114,*keep))
  for tag,shape in (("gate",(768,2048)),("up",(768,2048)),("down",(2048,768))):
   t=ts[f"blk.40.ffn_{tag}_exps.weight"];raw=t.data[114];hashes[tag]=hashlib.sha256(raw.tobytes()).hexdigest()
   x=gguf.quants.dequantize(raw,t.tensor_type).astype("<f4");assert x.shape==shape and np.isfinite(x).all();f.write(x.tobytes())
 # Distinct hypothesis: interaction, not a relaxed I12 threshold.
 plan=dict(rows=p["rows"],input_sha256=p["input_sha256"],expert43_sha256=p["expert_sha256"],expert40_sha256=m.sha(O/"expert40.bin"),expert40_raw_hashes=hashes,prior_result_sha256=m.sha(J/"result.json"),binary_sha256="ed6fab348c4b837b52f613c283ebe59155effb3a893a541eac6908c9cddf2a82",gates=dict(observer_kl_max=.01,observer_margin_abs_max=.25,b_witness_margin_delta_abs_max=.05,target_joint_gain_min=.05,target_joint_over_best_single_min=.05,target_interaction_min=.02,control_max_drop=.25),limits="Post-hoc pair selected on four I11 TRAIN witnesses. Same last prefix position; common two-layer observer; one E114 and one E122 extra CPU expert evaluation in joint arm, not a production eight-call optimization. No new source or quality qualification.")
 print("PLAN",m.put(O/"plan.json",plan),flush=True)
def analyze():
 p=m.rd(O/"plan.json");old=m.rd(J/"result.json",p["prior_result_sha256"]);g=p["gates"];files={};rows=[]
 for i,q in enumerate(p["rows"]):
  rec={};logits={}
  for a in range(4):
   f=O/"raw"/f"{i}-{a}.json";b=f.with_suffix(".bin");files[str(f.relative_to(O))]=m.sha(f);files[str(b.relative_to(O))]=m.sha(b);r=m.rd(f);x=np.fromfile(b,dtype="<f4").astype(np.float64)
   assert len(x)==120832 and np.isfinite(x).all() and r["mode"]==a and [z["layer"] for z in r["layers"]]==[40,43] and [z["patches"] for z in r["layers"]]==[int(bool(a&1)),int(bool(a&2))]
   assert abs(r["margin"]-(x[q["correct"]]-x[q["wrong"]]))<1e-7 and r["argmax"]==int(x.argmax())
   rec[a]=r;logits[a]=x
  f=J/"raw"/f"{i}-0.bin";assert m.sha(f)==old["files"][str(f.relative_to(J))];off=np.fromfile(f,dtype="<f4").astype(np.float64)
  f=J/"raw"/f"{i}-2.bin";assert m.sha(f)==old["files"][str(f.relative_to(J))]
  hist=old["rows"][i];v=[rec[a]["margin"] for a in range(4)];d=[v[a]-v[0] for a in (1,2,3)];inter=d[2]-d[0]-d[1]
  obs_kl=m.kl(off,logits[0]);obs=obs_kl<=g["observer_kl_max"] and abs(v[0]-hist["modes"]["0"]["margin"])<=g["observer_margin_abs_max"] and rec[0]["argmax"]==hist["modes"]["0"]["argmax"] and (v[0]>0)==(hist["modes"]["0"]["margin"]>0)
  b_witness=abs(d[1]-hist["margin_delta"])<=g["b_witness_margin_delta_abs_max"] and rec[2]["argmax"]==hist["modes"]["2"]["argmax"] and rec[2]["layers"][1]["replaced"]==hist["modes"]["2"]["replaced"]
  # layer40 executes before 43: A/AB must have identical 40 receipt, obs/B too.
  order=rec[1]["layers"][0]==rec[3]["layers"][0] and rec[0]["layers"][0]==rec[2]["layers"][0]
  target=i<2;gate=(d[2]>=g["target_joint_gain_min"] and d[2]-max(d[:2])>=g["target_joint_over_best_single_min"] and inter>=g["target_interaction_min"]) if target else d[2]>=-g["control_max_drop"]
  rows.append(dict(id=q["id"],kind=q["kind"],target=target,observer_kl=obs_kl,observer_gate=obs,b_witness=b_witness,upstream_order_gate=order,margin_deltas=d,interaction=inter,joint_over_best_single=d[2]-max(d[:2]),gate=gate,modes=rec))
 out=dict(status="ACTUAL_I13_CROSS_LAYER_FACTORIAL",plan_sha256=m.sha(O/"plan.json"),files=files,rows=rows,witness_gate=all(r["observer_gate"] and r["b_witness"] and r["upstream_order_gate"] for r in rows),interaction_gate=all(r["gate"] for r in rows),limits=p["limits"])
 print("RESULT",m.put(O/"result.json",out),json.dumps({k:out[k] for k in ("witness_gate","interaction_gate","rows")}),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
