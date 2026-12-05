"""I25 matched CE vs CE+actual student-prefix first-decision supervision; reuse I05 bridge."""
import pathlib as P,hashlib,json,sys,importlib.util,math
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";ARM=sys.argv[1] if len(sys.argv)==2 else "";O=D/"i25-matched-first-v1"/ARM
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
def first_loss(logits,mode,target,teacher=None):
 import torch
 import torch.nn.functional as F
 z=logits.float()
 if mode=="TEACHER_SOFT_FIRST":
  assert teacher is not None and teacher.shape==z.shape
  q=F.log_softmax(teacher.float(),dim=-1).detach()
  return F.kl_div(F.log_softmax(z,dim=-1),q,reduction="sum",log_target=True)
 assert mode=="SOURCE_HARD_FIRST_NO_TEACHER_ERROR_CLAIM" and teacher is None
 return F.cross_entropy(z.unsqueeze(0),torch.tensor([target],device=z.device))
def self_test():
 import torch
 torch.manual_seed(127)
 for mode in ("TEACHER_SOFT_FIRST","SOURCE_HARD_FIRST_NO_TEACHER_ERROR_CLAIM"):
  z=torch.randn(120832,requires_grad=True);q=torch.randn_like(z) if mode=="TEACHER_SOFT_FIRST" else None
  loss=first_loss(z,mode,212,q);loss.backward()
  expected=z.detach().softmax(0)
  if q is not None:expected-=q.softmax(0)
  else:expected[212]-=1
  assert (z.grad-expected).abs().max().item()<1e-6 and torch.isfinite(loss)
  if q is not None:assert abs(float(first_loss(q,mode,212,q)))<1e-6
 print("I25_FIRST_LOSS_SELFTEST_PASS",flush=True)
def main():
 assert ARM in ("ce","first")
 lease=json.loads((P.Path.home()/".cache/v100-shared-lease/lease.json").read_text());assert lease["project"]=="mt-pruning-platform" and lease["batch"]==lease["unit"]==f"r32-i25-first-{ARM}" and lease["kind"]=="gpu"
 assert f"/r32-i25-first-{ARM}.service" in P.Path("/proc/self/cgroup").read_text()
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
 p=pin(O.parent/"train.json","1eebdae078842c9280834aa05e8f4a55f0b2d7d6f48fdc1ef898c832aef496f4")
 plan=json.loads(p.read_text());assert plan["status"]=="SCOPED_MATCHED_FIRST_PILOT_INPUTS_NOT_OPTIMIZER_ADMITTED"
 rows=plan["rows"];by={r["id"]:r for r in rows};schedule=plan["schedule"]
 assert len(by)==7 and len(schedule)==8 and all(len(ids)==2 and [by[x]["direction"] for x in ids]==["zh-my","my-zh"] for ids in schedule)
 assert all(len(r["input_ids"])<=512 and r["input_ids"][-1]==120025 and 0<len(r["student_prompt_ids"])<=512 and r["first_target"]!=r["first_wrong"] and r["deployed_first_delta"]<0 for r in rows)
 weight=plan["auxiliary_weight"] if ARM=="first" else 0.
 assert plan["lr"]==5e-5 and plan["seed"]==127 and plan["steps"]==8
 soft={}
 for row in rows:
  if row["mode"]=="TEACHER_SOFT_FIRST":
   name=row["id"]+".f32";v=np.fromfile(pin(O.parent/name,plan["soft_logit_sha256"][name]),dtype="<f4")
   assert v.shape==(120832,) and np.isfinite(v).all() and int(v.argmax())==row["first_target"];soft[row["id"]]=torch.from_numpy(v).to("cuda")
  else:assert row["mode"]=="SOURCE_HARD_FIRST_NO_TEACHER_ERROR_CLAIM"
 assert len(soft)==3
 save(O/"plan.json",dict(input_sha256=sha(p),model_sha256=receipt["output_sha256"],base_sha256=sha(BASE),schedule=schedule,arm=ARM,auxiliary_weight=weight,loss="0.5 per direction normalized canonical CE plus weight*0.5 per direction first-decision KL or source-hard CE on actual student prefix",steps=8,lr=5e-5,seed=127,limits="Seven train sources, not independent generalization; NF4/MP bridge difference; one bounded matched pilot."))
 r=FusionReader()
 try:
  model=m.Model(r);iv=m.inventory(model);assert len(r.loaded)==336 and len(r.used)==9649 and iv["routed_quantized_linear"]==9024
  params={n:p for n,p in model.named_parameters() if p.requires_grad};assert len(params)==672 and sum(p.numel() for p in params.values())==10076160
  mods=dict(model.named_modules());target_hashes={}
  for q in pairs:
   w=mods[q["key"]];assert not w.quant and w.weight.dtype==torch.float16 and not w.weight.requires_grad and torch.count_nonzero(w.B).item()==0
   h=hashlib.sha256(w.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest();assert h==r.loaded[q["hf"]];target_hashes[q["gg"]]=h
  # Training bridge uses NF4 routed experts; demand actual pair-direction agreement before any optimizer update.
  pre=[]
  with torch.no_grad():
   for row in rows:
    t=torch.tensor([row["student_prompt_ids"]],device="cuda");z=model(t)[0,-1].float();assert torch.isfinite(z).all().item()
    margin=float(z[row["first_target"]]-z[row["first_wrong"]])
    pre.append(dict(id=row["id"],direction=row["direction"],training_bridge_margin=margin,deployed_margin=row["deployed_first_delta"],training_bridge_argmax=int(z.argmax()),original_wrong=row["first_wrong"]))
    del z,t
  gate=all(sum(x["direction"]==d and x["training_bridge_margin"]<0 for x in pre)>=2 for d in ("zh-my","my-zh"))
  save(O/"bridge-preflight.json",dict(status="PASS" if gate else "HOLD",rows=pre,criterion="at least two same negative decision margins in each direction; not numerical bridge identity",optimizer_updates=0))
  print("BRIDGE_PREFLIGHT",json.dumps(pre),gate,flush=True)
  assert gate,"I25 bridge does not preserve enough actual decision signs; no training"
  initial={k:p.detach().cpu().clone() for k,p in params.items()};frozen={k:(p,p._version) for k,p in model.named_parameters() if not p.requires_grad}
  opt=torch.optim.AdamW(list(params.values()),lr=5e-5);assert len(opt.state)==0
  torch.cuda.reset_peak_memory_stats();terms=[];grad=0.
  for j,ids in enumerate(schedule):
   opt.zero_grad(set_to_none=True);assert all(p.grad is None for p in params.values())
   step=dict(step=j+1,ce={},first={})
   for id_ in ids:
    row=by[id_];t=torch.tensor([row["input_ids"]],device="cuda");s=row["response_start"];z=model(t);assert torch.isfinite(z).all().item()
    n=t.shape[1]-s;loss=F.cross_entropy(z[0,s-1:-1].float(),t[0,s:],reduction="sum")/n;assert torch.isfinite(loss).item()
    (loss*.5).backward();step["ce"][row["direction"]]=dict(id=id_,tokens=n,nll=float(loss.detach()));del z,loss,t
    if weight:
     t=torch.tensor([row["student_prompt_ids"]],device="cuda");z=model(t)[0,-1].float();assert torch.isfinite(z).all().item()
     loss=first_loss(z,row["mode"],row["first_target"],soft.get(id_));assert torch.isfinite(loss).item()
     step["first"][row["direction"]]=dict(id=id_,mode=row["mode"],loss=float(loss.detach()),margin=float((z[row["first_target"]]-z[row["first_wrong"]]).detach()))
     (loss*weight*.5).backward();del z,loss,t
   assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values())
   grad=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(grad) and grad>0
   opt.step();torch.cuda.synchronize();assert all(p._version==v and p.grad is None for p,v in frozen.values())
   step["grad_norm"]=grad;step["peak"]=m.mem();terms.append(step)
   print("STEP",json.dumps(step),flush=True)
  changed=sum(not torch.equal(p.detach().cpu(),initial[k]) for k,p in params.items());assert changed>0
  ck=O/"step-000008.pt";torch.save(dict(schema="r32-fusion-f16-target-bridge-v1",step=8,anchor_sha256=receipt["output_sha256"],adapters={k:p.detach().cpu() for k,p in params.items()},optimizer=opt.state_dict()),ck)
  ck2=torch.load(ck,map_location="cpu",weights_only=True);assert all(torch.equal(ck2["adapters"][k],p.detach().cpu()) for k,p in params.items())
  save(O/"result.json",dict(status="ACTUAL_I25_MATCHED_FIRST_PILOT_ARM",plan_sha256=sha(O/"plan.json"),target_hashes=target_hashes,inventory=iv,checkpoint_sha256=sha(ck),terms=terms,grad_norm=grad,changed_adapter_tensors=changed,peak=m.mem(),limits="Eight actual steps and checkpoint reload; NOT export or quality. Frozen routed weights use NF4 rather than MP; F16 target bytes exact."))
  print("RESULT",sha(O/"result.json"),json.dumps(dict(terms=terms,grad_norm=grad,changed=changed,peak=m.mem())),flush=True)
 finally:r.close()
if __name__=="__main__":
 if ARM=="--self-test":self_test()
 else:main()
