"""I10 actual same-representation reference cache and KL backward preflight. No optimizer update."""
import pathlib as P,hashlib,json,sys,importlib.util,math
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i10-retention-bridge-v1"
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
 lease=json.loads((P.Path.home()/".cache/v100-shared-lease/lease.json").read_text());assert lease["project"]=="mt-pruning-platform" and lease["batch"]==lease["unit"]=="r32-i10-retention-bridge-v1" and lease["kind"]=="gpu"
 assert "/r32-i10-retention-bridge-v1.service" in P.Path("/proc/self/cgroup").read_text()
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
 lossmod=load(pin(D/"i10-retention-kl.py","698e833d2a714c1c9d8278cb65f8c7ca48c425bb799647bc18a1bc39b49a79bf"),"retention_loss")
 manifest_path=pin(D/"i10-retention-source-v1/retain.jsonl","8cfedd02adc736e16faac191a7639b86a6e3871f4fd04e44a14458c899f325fd")
 rows=list(map(json.loads,manifest_path.read_text().splitlines()))
 assert len(rows)==7 and all(len(r["input_ids"])<=512 and r["input_ids"][-1]==120025 for r in rows)
 assert {d:sum(r["direction"]==d for r in rows) for d in ("zh-my","my-zh")}=={"zh-my":3,"my-zh":4}
 save(O/"plan.json",dict(retain_sha256=sha(manifest_path),anchor_sha256=receipt["output_sha256"],base_sha256=sha(BASE),loss_sha256=sha(D/"i10-retention-kl.py"),k=32,chunk=16,steps=0,seed=127,limits="Same frozen hybrid bridge reference cache; grad-enabled forward, detach cache, actual backward at unchanged parameters. No optimizer update or quality claim."))
 r=FusionReader()
 try:
  model=m.Model(r);iv=m.inventory(model);assert len(r.loaded)==336 and len(r.used)==9649 and iv["routed_quantized_linear"]==9024
  params={n:p for n,p in model.named_parameters() if p.requires_grad};assert len(params)==672 and sum(p.numel() for p in params.values())==10076160
  mods=dict(model.named_modules());target_hashes={}
  for q in pairs:
   w=mods[q["key"]];assert not w.quant and w.weight.dtype==torch.float16 and not w.weight.requires_grad and torch.count_nonzero(w.B).item()==0
   h=hashlib.sha256(w.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest();assert h==r.loaded[q["hf"]];target_hashes[q["gg"]]=h
  initial={k:p.detach().cpu().clone() for k,p in params.items()};frozen={k:(p,p._version) for k,p in model.named_parameters() if not p.requires_grad}
  torch.cuda.reset_peak_memory_stats();cache={};terms=[]
  for row in rows:
   t=torch.tensor([row["input_ids"]],device="cuda");s=row["response_start"];z=model(t)
   c=lossmod.make_cache(z[0,s-1:-1],32,16)
   # Verify identical graph path (same actual logits), not no-grad vs grad-enabled replay.
   loss=lossmod.retention_kl(z[0,s-1:-1],c,16)
   assert torch.isfinite(loss).item() and abs(float(loss.detach()))<1e-5
   loss.backward();torch.cuda.synchronize()
   assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values())
   norm=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(norm)
   for p in params.values():p.grad=None
   assert all(p._version==v and p.grad is None for p,v in frozen.values())
   terms.append(dict(id=row["id"],direction=row["direction"],tokens=t.shape[1]-s,zero_kl=float(loss.detach()),zero_gradient_norm=norm,peak=m.mem()))
   cache[row["id"]]=c;del z,loss,t
   print("REFERENCE",json.dumps(terms[-1]),flush=True)
  assert all(torch.equal(p.detach().cpu(),initial[k]) for k,p in params.items())
  # Test nonzero KL gradient on one genuinely different distribution by a small,
  # controlled logit perturbation; no model parameter changes.
  row=rows[0];t=torch.tensor([row["input_ids"]],device="cuda");s=row["response_start"];z=model(t)
  x=z[0,s-1:-1];ids=cache[row["id"]]["ids"][:,0:1].to(x.device)
  bias=torch.zeros_like(x).scatter(1,ids,0.25)
  loss=lossmod.retention_kl(x+bias,cache[row["id"]],16)
  assert torch.isfinite(loss).item() and float(loss.detach())>0
  loss.backward();torch.cuda.synchronize()
  assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values())
  norm=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(norm) and norm>0
  assert all(torch.equal(p.detach().cpu(),initial[k]) for k,p in params.items())
  assert all(p._version==v and p.grad is None for p,v in frozen.values())
  ck=O/"reference-cache.pt";torch.save(dict(schema="r32-i10-top32-tail-v1",retain_sha256=sha(manifest_path),anchor_sha256=receipt["output_sha256"],seed=127,cache=cache),ck)
  ck2=torch.load(ck,map_location="cpu",weights_only=True);assert all(torch.equal(ck2["cache"][k]["ids"],v["ids"]) and torch.equal(ck2["cache"][k]["log_probs"],v["log_probs"]) for k,v in cache.items())
  result=dict(status="ACTUAL_I10_RETENTION_BRIDGE_PREFLIGHT",plan_sha256=sha(O/"plan.json"),cache_sha256=sha(ck),inventory=iv,target_hashes=target_hashes,terms=terms,perturbed_kl=float(loss.detach()),perturbed_grad_norm=norm,peak=m.mem(),optimizer_steps=0,limits="Same actual hybrid training representation; 7 reference paths. Synthetic logit perturbation on real forward tests nonzero gradient only; no quality, no update. Cache must be bound to exact initialization in future training.")
  save(O/"result.json",result);print("RESULT",sha(O/"result.json"),json.dumps({k:v for k,v in result.items() if k!="target_hashes"}),flush=True)
 finally:r.close()
if __name__=="__main__":main()
