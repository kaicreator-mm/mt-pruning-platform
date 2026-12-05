"""I12 prepare pinned single expert sidecar and four frozen I11 witnesses; analyze
actual off/observe/swap logits. Diagnostic extra CPU expert evaluation, not an
8-call deployment optimization."""
import pathlib as P, json,hashlib,sys,struct,importlib.util
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";I=D/"i11-task-route-v1";O=D/"i12-expert-swap-v1"
s=importlib.util.spec_from_file_location("route",D/"i11-task-route.py");m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.sha(D/"i11-task-route.py")=="5c32f9831594c0822280b337bfefadf1ec89da86b65995ae1f8657c34fe5c633"
def prepare():
 r=m.rd(I/"l43-same-hidden-result.json","dad02f68f2ab9aeb7adfc83f1c3190d26eb47ae202b36c8efd40bdacf6de5395");assert r["local_screen_pass"]
 p=m.rd(I/"plan.json","98b55a2337b5dc39d1c27f408235760196e4e84634abb989f48418172c1867a2")
 mask=m.rd(R/"r28-mask-design/out/mask-robust64.json","b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3");keep=(mask.get("kept") or mask)["43"]
 assert 122 not in keep
 model=R/"r30-fast-teacher-v1/k128-q4_k_m.gguf";assert m.sha(model)==m.MODELS["teacher"][0]
 sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
 reader=gguf.GGUFReader(model);ts={t.name:t for t in reader.tensors}
 O.mkdir(mode=0o700)
 with (O/"expert.bin").open("xb") as f:
  f.write(struct.pack("<67i",0x49313231,43,122,*keep))
  for tag,shape in (("gate",(768,2048)),("up",(768,2048)),("down",(2048,768))):
   t=ts[f"blk.43.ffn_{tag}_exps.weight"];raw=t.data[122];assert hashlib.sha256(raw.tobytes()).hexdigest()==r["raw_expert_hashes"][f"teacher/122/{tag}"]
   x=gguf.quants.dequantize(raw,t.tensor_type).astype("<f4");assert x.shape==shape and np.isfinite(x).all();f.write(x.tobytes())
 with (O/"inputs.txt").open("x") as f:
  f.write("4\n")
  for q in p["rows"]:f.write(f'{len(q["prompt"])} {q["correct"]} {q["wrong"]}\n'+" ".join(map(str,q["prompt"]))+"\n")
 # thresholds fixed before observing new logits; allow small observer perturbation
 # while requiring exact argmax and unchanged correct-vs-wrong preference.
 print("PLAN",m.put(O/"plan.json",dict(rows=p["rows"],input_sha256=m.sha(O/"inputs.txt"),expert_sha256=m.sha(O/"expert.bin"),model_sha256=m.MODELS["AF"][0],local_result_sha256=m.sha(I/"l43-same-hidden-result.json"),binary_sha256="8c30bfd7e16f5b4389e5ada929c63a4fd1eff2effc35f9deee31ac3d72812759",gates=dict(off_historical_kl_max=.0001,observer_kl_max=.01,observer_margin_abs_max=.25,target_margin_min_gain=.05,control_margin_max_drop=.25),limits="Four I11 TRAIN witnesses, intervention on last prefix token only, no new source. Replaces output contribution at fixed weight after computing original eight, adds one CPU expert calculation; not production eight-call execution.")),flush=True)
def analyze():
 p=m.rd(O/"plan.json");assert m.sha(O/"inputs.txt")==p["input_sha256"] and m.sha(O/"expert.bin")==p["expert_sha256"]
 local=m.rd(I/"l43-same-hidden-result.json",p["local_result_sha256"]);old=m.rd(D/"i03-task-path-v1/plan.json","ef9f6fdcb0a70f179aedf094fb857d7c5ba42c56f661de026143280a3b5961ff")
 files={};rows=[]
 for i,q in enumerate(p["rows"]):
  logits={};rec={}
  for a in range(3):
   f=O/"raw"/f"{i}-{a}.json";b=f.with_suffix(".bin");files[str(f.relative_to(O))]=m.sha(f);files[str(b.relative_to(O))]=m.sha(b);r=m.rd(f);x=np.fromfile(b,dtype="<f4").astype(np.float64);assert len(x)==120832 and np.isfinite(x).all() and r["mode"]==a and r["patches"]==int(a==2)
   assert abs(r["margin"]-(x[q["correct"]]-x[q["wrong"]]))<1e-7 and r["argmax"]==int(x.argmax());logits[a]=x;rec[a]=r
  f=D/"i03-task-path-v1"/"AF"/f'{q["index"]}-0.bin';assert m.sha(f)==q["old_hashes"]["AF"]
  hist=m.trace(f,len(q["prompt"]),len(q["prompt"])+len(old["rows"][q["index"]]["forced"]),64,0)[-1][1]
  g=p["gates"];off,obs,swap=rec[0],rec[1],rec[2];delta=swap["margin"]-obs["margin"];hk=m.kl(hist,logits[0]);ok=m.kl(logits[0],logits[1])
  exact_slot=obs["replaced"]==swap["replaced"]==local["rows"][i]["replaced_original_expert"] and obs["slot"]==swap["slot"] and abs(obs["weight"]-swap["weight"])<1e-7
  eq=hk<=g["off_historical_kl_max"] and int(hist.argmax())==off["argmax"]==obs["argmax"] and ok<=g["observer_kl_max"] and abs(obs["margin"]-off["margin"])<=g["observer_margin_abs_max"] and (obs["margin"]>0)==(off["margin"]>0)
  target=local["rows"][i]["teacher_selected_122"];passed=delta>=g["target_margin_min_gain"] if target else delta>=-g["control_margin_max_drop"]
  rows.append(dict(id=q["id"],kind=q["kind"],target=target,off_historical_kl=hk,observer_kl=ok,observer_gate=eq,slot_match=exact_slot,margin_delta=delta,local_margin_gate=passed,modes=rec))
 result=dict(status="ACTUAL_I12_ONE_POSITION_RUNTIME_INTERVENTION",plan_sha256=m.sha(O/"plan.json"),files=files,rows=rows,witness_gate=all(r["observer_gate"] and r["slot_match"] for r in rows),margin_gate=all(r["local_margin_gate"] for r in rows),limits=p["limits"]+" Thresholds are scoped diagnostic gates; no independent source/general quality.")
 print("RESULT",m.put(O/"result.json",result),json.dumps({k:result[k] for k in ("witness_gate","margin_gate","rows")}),flush=True)
if __name__=="__main__":{"prepare":prepare,"analyze":analyze}[sys.argv[1]]()
