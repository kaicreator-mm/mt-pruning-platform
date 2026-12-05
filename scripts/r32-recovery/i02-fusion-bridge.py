"""I02: preserve actual Fusion F16 target weights in training; NF4 routed experts
remain an explicitly different training representation. One real optimizer step
is a bridge feasibility probe, not restoration training or a promoted model."""
import pathlib as P,hashlib,json,sys,importlib.util,math
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i02-fusion-bridge-v1"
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
 lease=json.loads((P.Path.home()/".cache/v100-shared-lease/lease.json").read_text());assert lease["project"]=="mt-pruning-platform" and lease["batch"]==lease["unit"]=="r32-i02-fusion-bridge-v1" and lease["kind"]=="gpu"
 assert "/r32-i02-fusion-bridge-v1.service" in P.Path("/proc/self/cgroup").read_text()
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
 p=pin(R/"r31-scale-training-v1/risk-frozen-v1/dataset-frozen/train-lineage.jsonl","81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018")
 by={r["id"]:r for r in map(json.loads,p.read_text().splitlines())}
 ids=["gemini-scale01-zh-my-001453","gemini-scale01-my-zh-000462"];rows=[by[i] for i in ids]
 assert all(len(r["input_ids"])<=512 and r["input_ids"][-1]==120025 for r in rows)
 save(O/"plan.json",dict(source_sha256=sha(p),model_sha256=receipt["output_sha256"],base_sha256=sha(BASE),ids=ids,loss="0.5 per direction response-token CE",steps=1,lr=5e-5,limits="Mechanical probe only; exact 336 deployment F16 targets; HF→NF4 routed experts, other HF weights/forward differ from GGUF MP runtime. No end-to-end equivalence claim."))
 r=FusionReader()
 try:
  model=m.Model(r);iv=m.inventory(model);assert len(r.loaded)==336 and len(r.used)==9649 and iv["routed_quantized_linear"]==9024
  params={n:p for n,p in model.named_parameters() if p.requires_grad};assert len(params)==672 and sum(p.numel() for p in params.values())==10076160
  mods=dict(model.named_modules());target_hashes={}
  for q in pairs:
   w=mods[q["key"]];assert not w.quant and w.weight.dtype==torch.float16 and not w.weight.requires_grad and torch.count_nonzero(w.B).item()==0
   h=hashlib.sha256(w.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest();assert h==r.loaded[q["hf"]];target_hashes[q["gg"]]=h
  initial={k:p.detach().cpu().clone() for k,p in params.items()};frozen={k:(p,p._version) for k,p in model.named_parameters() if not p.requires_grad}
  opt=torch.optim.AdamW(list(params.values()),lr=5e-5);assert len(opt.state)==0;opt.zero_grad(set_to_none=True);assert all(p.grad is None for p in params.values())
  torch.cuda.reset_peak_memory_stats();terms={}
  # Serial backward for each row, equal direction contribution; no cross-row graph retention.
  for row in rows:
   t=torch.tensor([row["input_ids"]],device="cuda");s=row["response_start"];z=model(t);assert torch.isfinite(z).all().item()
   n=t.shape[1]-s;loss=F.cross_entropy(z[0,s-1:-1],t[0,s:],reduction="sum")/n;assert torch.isfinite(loss).item()
   (loss*.5).backward();terms[row["direction"]]=dict(tokens=n,nll=float(loss.detach()));del z,loss,t
  assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values())
  grad=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(grad) and grad>0
  opt.step();torch.cuda.synchronize();assert all(p._version==v and p.grad is None for p,v in frozen.values())
  changed=sum(not torch.equal(p.detach().cpu(),initial[k]) for k,p in params.items());assert changed>0
  ck=O/"step-000001.pt";torch.save(dict(schema="r32-fusion-f16-target-bridge-v1",step=1,anchor_sha256=receipt["output_sha256"],adapters={k:p.detach().cpu() for k,p in params.items()},optimizer=opt.state_dict()),ck)
  ck2=torch.load(ck,map_location="cpu",weights_only=True);assert all(torch.equal(ck2["adapters"][k],p.detach().cpu()) for k,p in params.items())
  save(O/"result.json",dict(status="ACTUAL_FUSION_F16_TARGET_NF4_BRIDGE_BACKWARD",plan_sha256=sha(O/"plan.json"),target_hashes=target_hashes,inventory=iv,checkpoint_sha256=sha(ck),terms=terms,grad_norm=grad,changed_adapter_tensors=changed,peak=m.mem(),limits="One actual step and checkpoint reload; NOT full deployed function equivalence, export or quality. Frozen routed weights use NF4 rather than MP; F16 target bytes exact."))
  print("RESULT",sha(O/"result.json"),json.dumps(dict(terms=terms,grad_norm=grad,changed=changed,peak=m.mem())),flush=True)
 finally:r.close()
if __name__=="__main__":main()
