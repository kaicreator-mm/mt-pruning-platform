"""I10 matched preservation pilot: CE vs CE + fixed coarse retention KL, 11 steps each."""
import pathlib as P,hashlib,json,sys,importlib.util,math
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";ARM=sys.argv[1] if len(sys.argv)==2 else "";O=D/f"i10-retention-train-{ARM}-v1"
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
 assert ARM in ("ce","retain")
 lease=json.loads((P.Path.home()/".cache/v100-shared-lease/lease.json").read_text());assert lease["project"]=="mt-pruning-platform" and lease["batch"]==lease["unit"]==f"r32-i10-retention-train-{ARM}-v1" and lease["kind"]=="gpu"
 assert f"/r32-i10-retention-train-{ARM}-v1.service" in P.Path("/proc/self/cgroup").read_text()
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
 replay=json.loads(pin(D/"i10-retention-replay-v1/result.json","3a9ffa53bdfeb6ec08b8e9c29206821f3ac04c827e533c8dc1906868b48c229c").read_text())
 assert replay["optimizer_steps"]==0 and len(replay["terms"])==7 and all(t["replay_kl"]==0 and t["replay_gradient_norm"]==0 and t["rankwise_top32_match"]==1 for t in replay["terms"])
 schedule_file=pin(D/"i10-retention-schedule-v1/schedule.json","ff106c1ba89c4f39636b0bd60b27c01c575b3ed234adedc2ab2d3fdf80ad579a")
 sched=json.loads(schedule_file.read_text());schedule=sched["steps"];assert len(schedule)==11 and sched["retain_sha256"]==sha(manifest_path)
 train=pin(D/"i01-source-target-v1/train.jsonl","255a56d11b1bee44b7fc015d682db530cd6e292f14f11a801cf706194b737472")
 recmod=load(pin(D/"i04-semantic-contrast-v2.py","4ed4804e0a1176ce45817f502da27b616f1d39753511c026b4b3729cdbe0f40d"),"recovery_rows")
 recovery,_=recmod.read_pairs(D/"i03-task-path-v1/plan.json",train)
 by={r["id"]:r for r in recovery};keep={r["id"]:r for r in rows}
 assert len(by)==20 and len(keep)==7 and not set(by)&set(keep)
 assert all(len(r["input_ids"])<=512 and r["input_ids"][-1]==120025 for r in recovery)
 assert {i for t in schedule for i in t["recovery"]}==set(by) and {i for t in schedule for i in t["retention"]}==set(keep)
 for t in schedule:
  assert [by[i]["direction"] for i in t["recovery"]]==["zh-my","my-zh"]
  assert [keep[i]["direction"] for i in t["retention"]]==["zh-my","my-zh"]
 weight=1.0 if ARM=="retain" else 0.0
 save(O/"plan.json",dict(arm=ARM,retain_sha256=sha(manifest_path),anchor_sha256=receipt["output_sha256"],base_sha256=sha(BASE),loss_sha256=sha(D/"i10-retention-kl.py"),recovery_sha256=sha(train),schedule_sha256=sha(schedule_file),cache_sha256=replay["cache_sha256"],replay_sha256=sha(D/"i10-retention-replay-v1/result.json"),k=32,chunk=16,steps=11,seed=127,lr=5e-5,weight=weight,loss="0.5 per direction mean recovery CE plus weight*0.5 per direction mean retained source coarse KL; same rows and forward/backward in both arms",limits="One fixed weight, no tuning sweep; preservation is measured against frozen hybrid reference, not full KL or deployment quality."))
 r=FusionReader()
 try:
  model=m.Model(r);iv=m.inventory(model);assert len(r.loaded)==336 and len(r.used)==9649 and iv["routed_quantized_linear"]==9024
  params={n:p for n,p in model.named_parameters() if p.requires_grad};assert len(params)==672 and sum(p.numel() for p in params.values())==10076160
  mods=dict(model.named_modules());target_hashes={}
  for q in pairs:
   w=mods[q["key"]];assert not w.quant and w.weight.dtype==torch.float16 and not w.weight.requires_grad and torch.count_nonzero(w.B).item()==0
   h=hashlib.sha256(w.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest();assert h==r.loaded[q["hf"]];target_hashes[q["gg"]]=h
  initial={k:p.detach().cpu().clone() for k,p in params.items()};frozen={k:(p,p._version) for k,p in model.named_parameters() if not p.requires_grad}
  prior=D/"i10-retention-bridge-v1"
  pre=json.loads(pin(prior/"result.json","0b54327bcf52aca66b6cae4d261222651eaf87203faf90878d63fd5bec8da9e9").read_text())
  assert pre["optimizer_steps"]==0 and pre["target_hashes"]==target_hashes
  ck=pin(prior/"reference-cache.pt","1a02c4394a09a06236d2d4ac7f5aa48dcd9d33e42dbfd3f6a032f48330cd08a1")
  zc=torch.load(ck,map_location="cpu",weights_only=True)
  assert zc["schema"]=="r32-i10-top32-tail-v1" and zc["seed"]==127 and zc["anchor_sha256"]==receipt["output_sha256"] and zc["retain_sha256"]==sha(manifest_path)
  cache=zc["cache"];assert set(cache)=={row["id"] for row in rows}
  opt=torch.optim.AdamW(list(params.values()),lr=5e-5);assert len(opt.state)==0
  torch.cuda.reset_peak_memory_stats();terms=[]
  for j,st in enumerate(schedule):
   opt.zero_grad(set_to_none=True);assert all(p.grad is None for p in params.values())
   step=dict(step=j+1,ce={},retention={})
   for id_ in st["recovery"]:
    row=by[id_];t=torch.tensor([row["input_ids"]],device="cuda");s=row["response_start"];z=model(t)
    n=t.shape[1]-s;loss=F.cross_entropy(z[0,s-1:-1].float(),t[0,s:],reduction="sum")/n
    assert torch.isfinite(loss).item();(loss*.5).backward()
    step["ce"][row["direction"]]=dict(id=id_,tokens=n,nll=float(loss.detach()));del z,loss,t
   for id_ in st["retention"]:
    row=keep[id_];t=torch.tensor([row["input_ids"]],device="cuda");s=row["response_start"];z=model(t)
    loss=lossmod.retention_kl(z[0,s-1:-1],cache[id_],16)
    assert torch.isfinite(loss).item() and float(loss.detach())>=-1e-5
    (loss*(.5*weight)).backward()
    step["retention"][row["direction"]]=dict(id=id_,tokens=t.shape[1]-s,kl=float(loss.detach()));del z,loss,t
   assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values())
   grad=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(grad) and grad>0
   opt.step();torch.cuda.synchronize();assert all(p._version==v and p.grad is None for p,v in frozen.values())
   step["grad_norm"]=grad;step["peak"]=m.mem();terms.append(step);print("STEP",json.dumps(step),flush=True)
  changed=sum(not torch.equal(p.detach().cpu(),initial[k]) for k,p in params.items());assert changed>0
  ck=O/"step-000011.pt";torch.save(dict(schema="r32-fusion-f16-target-bridge-v1",step=11,anchor_sha256=receipt["output_sha256"],adapters={k:p.detach().cpu() for k,p in params.items()},optimizer=opt.state_dict()),ck)
  ck2=torch.load(ck,map_location="cpu",weights_only=True);assert all(torch.equal(ck2["adapters"][k],p.detach().cpu()) for k,p in params.items())
  result=dict(status="ACTUAL_I10_MATCHED_RETENTION_ARM",plan_sha256=sha(O/"plan.json"),target_hashes=target_hashes,inventory=iv,checkpoint_sha256=sha(ck),terms=terms,grad_norm=grad,changed_adapter_tensors=changed,peak=m.mem(),optimizer_steps=11,limits="Actual training only; requires same-mask export and native200 paired quality evaluation. Coarse KL is not full KL.")
  save(O/"result.json",result);print("RESULT",sha(O/"result.json"),json.dumps(dict(terms=terms,changed=changed,peak=m.mem())),flush=True)
 finally:r.close()
if __name__=="__main__":main()
