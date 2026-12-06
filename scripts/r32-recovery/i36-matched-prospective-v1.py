"""I36 matched CE vs source-conditioned prospective contrast; reuse actual Fusion bridge."""
import pathlib as P,hashlib,json,sys,importlib.util,math
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";ARM=sys.argv[1] if len(sys.argv)==2 else "";O=D/"i36-prospective-recovery-v1"/ARM
BASE=R/"r29-k64-qlora-feas-v1/nf4-feasibility-v3.py";FUS=D/"anchor-fusion-v1/k64-q4mp.gguf"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,str(p);return p
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def save(p,x):
 with p.open("x") as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
def main():
 assert ARM in ("ce","contrast")
 lease=json.loads((P.Path.home()/".cache/v100-shared-lease/lease.json").read_text());assert lease["project"]=="mt-pruning-platform" and lease["batch"]==lease["unit"]==f"r32-i36-prospective-{ARM}" and lease["kind"]=="gpu"
 assert f"/r32-i36-prospective-{ARM}.service" in P.Path("/proc/self/cgroup").read_text()
 import torch,numpy as np
 import torch.nn.functional as F
 sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"))
 import gguf
 torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127);assert torch.cuda.get_device_capability()==(7,0)
 m=load(pin(BASE,"277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4"),"bridge_base")
 f=pin(FUS,"a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170")
 receipt=json.loads(pin(D/"anchor-fusion-v1/receipt.json","9d5338193b9a24472dba17225dfba162d90a0a1d35f6f1560f45e2a87f462e97").read_text())
 merge=load(pin(R/"r30-k64-distill-v2/merge-v3.py","61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77"),"bridge_mapping")
 pairs=merge.pairs();assert len(pairs)==336
 mapping={q["hf"]:q for q in pairs};stat={q["name"]:q for q in receipt["stats"]}
 reader=gguf.GGUFReader(f);ts={t.name:t for t in reader.tensors};assert len(ts)==766 and set(stat)=={q["gg"] for q in pairs}
 # Use the rounded actual deployment target matrices, rather than requantizing
 # them to NF4 or averaging incompatible LoRA factors.
 class FusionReader(m.Reader):
  def __init__(self):super().__init__();self.loaded={}
  def get(self,key):
   if key not in mapping:return super().get(key)
   q=mapping[key];t=ts[q["gg"]];a=np.array(t.data,copy=True)
   assert t.tensor_type==gguf.GGMLQuantizationType.F16 and a.dtype==np.float16
   h=hashlib.sha256(a.tobytes()).hexdigest();assert h==stat[q["gg"]]["sha256"] and np.isfinite(a).all()
   self.used.add(key);self.loaded[key]=h;return torch.from_numpy(a)
 # Only adapter-bearing linear layers are F16. Routed expert QLinear stays NF4.
 old=m.QLinear
 class HybridLinear(old):
  def __init__(self,w,adapt=False,quant=True):super().__init__(w,adapt,False if adapt else quant)
 m.QLinear=HybridLinear
 O.mkdir(mode=0o700)
 p=pin(O.parent/"train.json","1f5103269f00306a08986612c5b6b6ac61222d2234566d12105809bbe30e6864")
 plan=json.loads(p.read_text());assert plan["status"]=="I36_CANDIDATE_INPUTS_NOT_OPTIMIZER_ADMITTED"
 baseline=pin(O.parent/"baseline-readback.json","f2c7d63ef1af8ae52447e4258cbf59debd1ae31caac9c6f38a78f93d00ab65ad")
 br=json.loads(baseline.read_text());assert len(br["rows"])==44 and len(br["files"])==138
 assert all(sha(R/n)==h for n,h in br["files"].items())
 assert all(r["finish"]=="eos" for r in br["rows"])
 obj=load(pin(D/"i36_source_contrast.py","64493703c099b9d1e6b553745d103ea5b116eee63cd4fd125720ad26c6bfd8a6"),"source_contrast")
 pairs_by={q["id"]:q for q in plan["fit"]};replay={q["id"]:q for q in plan["replay"]};schedule=plan["schedule"]
 assert len(pairs_by)==9 and len(replay)==18 and len(plan["hold"])==4
 assert not set(pairs_by)&set(replay) and not {q["id"] for q in plan["hold"]}&(set(pairs_by)|set(replay))
 assert {s["pair"] for s in schedule}==set(pairs_by) and {s[k] for s in schedule for k in ("zh_my","my_zh")}==set(replay)
 assert all(replay[s[k]]["direction"]==di for s in schedule for k,di in (("zh_my","zh-my"),("my_zh","my-zh")))
 assert plan["seed"]==127 and plan["lr"]==5e-5 and plan["steps"]==9 and plan["ce_weights"]==[.125,.125,.5,.25]
 for q in pairs_by.values():
  a,b=q["variants"];assert {a["role"],b["role"]}=={"request","future"} and a["target_ids"]!=b["target_ids"]
  assert all(len(x["prompt_ids"])+len(y["target_ids"])<=512 and y["target_ids"][-1]==120025 for x in (a,b) for y in (a,b))
 # Source-grounded natural greedy diagnostic, frozen before either optimizer.
 failed={"000536","001137","001128","000641","000926","000531"}
 assert len([i for i in pairs_by if i.rsplit("-",1)[1] in failed])==6
 weight=plan["auxiliary_weight"] if ARM=="contrast" else 0.;assert plan["auxiliary_weight"]==.25
 save(O/"plan.json",dict(input_sha256=sha(p),baseline_sha256=sha(baseline),model_sha256=receipt["output_sha256"],base_sha256=sha(BASE),schedule=schedule,arm=ARM,auxiliary_weight=weight,ce_weights=plan["ce_weights"],steps=9,lr=5e-5,seed=127,limits="9 fit pairs, 18 general supervised replay targets, not independent qualification; contrast extra backward compute, NF4/MP bridge difference. Replay is not all incumbent-correct retention. Held sources never optimized."))
 r=FusionReader()
 try:
  model=m.Model(r);model.eval();iv=m.inventory(model);assert len(r.loaded)==336 and len(r.used)==9649 and iv["routed_quantized_linear"]==9024
  params={n:p for n,p in model.named_parameters() if p.requires_grad};assert len(params)==672 and sum(p.numel() for p in params.values())==10076160
  mods=dict(model.named_modules());target_hashes={}
  for q in pairs:
   w=mods[q["key"]];assert not w.quant and w.weight.dtype==torch.float16 and not w.weight.requires_grad and torch.count_nonzero(w.B).item()==0
   h=hashlib.sha256(w.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest();assert h==r.loaded[q["hf"]];target_hashes[q["gg"]]=h
  pre=[]
  for q in pairs_by.values():
   z=obj.pair_scores(model,q["variants"],"cuda");margins=[c-g for g,c in z];assert all(math.isfinite(x) for x in margins)
   pre.append(dict(id=q["id"],nll=z,source_margins=margins,natural_role_fail=q["id"].rsplit("-",1)[1] in failed))
  # Negative source margin on at least two actual failure bases is a scoped
  # training-bridge relevance check, NOT equivalence to deployed logits.
  gate=sum(x["natural_role_fail"] and min(x["source_margins"])<=0 for x in pre)>=2
  save(O/"bridge-preflight.json",dict(status="PASS" if gate else "HOLD",rows=pre,criterion="at least two natural failure bases with nonpositive source margin in training bridge",optimizer_updates=0))
  print("BRIDGE_PREFLIGHT",json.dumps(pre),gate,flush=True)
  assert gate,"I36 source-conditioned margin not supported in training bridge; no optimization"
  initial={k:p.detach().cpu().clone() for k,p in params.items()};frozen={k:(p,p._version) for k,p in model.named_parameters() if not p.requires_grad}
  opt=torch.optim.AdamW(list(params.values()),lr=5e-5);assert len(opt.state)==0
  torch.cuda.reset_peak_memory_stats();terms=[];grad=0.
  for j,s in enumerate(schedule):
   opt.zero_grad(set_to_none=True);assert all(p.grad is None for p in params.values())
   step=dict(step=j+1,pair=s["pair"],contrast=obj.pair_backward(model,pairs_by[s["pair"]]["variants"],"cuda",ce_weight=.125,aux_weight=weight),replay={})
   for key,w in (("zh_my",.5),("my_zh",.25)):
    row=replay[s[key]];ids=row["input_ids"];start=row["response_start"]
    loss=obj.nll(model,ids[:start],ids[start:],"cuda");assert torch.isfinite(loss).item()
    (loss*w).backward();step["replay"][key]=dict(id=row["id"],weight=w,nll=float(loss.detach()));del loss
   assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values())
   grad=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(grad) and grad>0
   opt.step();torch.cuda.synchronize();assert all(p._version==v and p.grad is None for p,v in frozen.values())
   step["grad_norm"]=grad;step["peak"]=m.mem();terms.append(step)
   print("STEP",json.dumps(step),flush=True)
  changed=sum(not torch.equal(p.detach().cpu(),initial[k]) for k,p in params.items());assert changed>0
  ck=O/"step-000009.pt";torch.save(dict(schema="r32-fusion-f16-target-bridge-v1",step=9,anchor_sha256=receipt["output_sha256"],adapters={k:p.detach().cpu() for k,p in params.items()},optimizer=opt.state_dict()),ck)
  ck2=torch.load(ck,map_location="cpu",weights_only=True);assert all(torch.equal(ck2["adapters"][k],p.detach().cpu()) for k,p in params.items())
  save(O/"result.json",dict(status="ACTUAL_I36_MATCHED_PROSPECTIVE_PILOT_ARM",plan_sha256=sha(O/"plan.json"),target_hashes=target_hashes,inventory=iv,checkpoint_sha256=sha(ck),terms=terms,grad_norm=grad,changed_adapter_tensors=changed,peak=m.mem(),limits="Nine actual steps and checkpoint reload; NOT export or quality. Frozen routed weights NF4 rather than MP; F16 target bytes exact. Treatment adds crossed-source objective and extra compute."))
  print("RESULT",sha(O/"result.json"),json.dumps(dict(terms=terms,grad_norm=grad,changed=changed,peak=m.mem())),flush=True)
 finally:r.close()
if __name__=="__main__":main()
