"""I04/I05 bounded matched restoration: CE vs CE + canonical path contrast.
Fresh exact Fusion target weights, never resume the one-step bridge checkpoint.
Only the contrast objective differs; no new hyperparameter sweep.
"""
import pathlib as P,hashlib,json,sys,importlib.util,math,collections as C
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i04-matched-path-v2"
BASE=R/"r29-k64-qlora-feas-v1/nf4-feasibility-v3.py";FUS=D/"anchor-fusion-v1/k64-q4mp.gguf"
DIRS=("zh-my","my-zh")
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,str(p);return p
def rd(p,h=None):
 if h:pin(p,h)
 return json.loads(p.read_text())
def put(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def prepare():
 data=rd(D/"i01-source-target-v1/result.json","c3faa4110c19885f2151e802ef023cb48254c7e3a624794b3e66583c209eb363")
 p=pin(D/"i01-source-target-v1/train.jsonl",data["files"]["train.jsonl"]);rows=list(map(json.loads,p.read_text().splitlines()));by={r["id"]:r for r in rows};assert len(by)==20
 q=rd(D/"i03-task-path-v1/plan.json","ef9f6fdcb0a70f179aedf094fb857d7c5ba42c56f661de026143280a3b5961ff")
 result=rd(D/"i03-task-path-v1/result.json","fc2ba7b5b71a9848b09f0e3b2a294031fd63a77082cd5ae2e0aa4c6737e859f3")
 assert result["plan_sha256"]==sha(D/"i03-task-path-v1/plan.json")
 pairs={}
 for a,b in zip(q["rows"][::2],q["rows"][1::2]):
  assert a["id"]==b["id"] and a["prompt"]==b["prompt"] and a["label"]=="correct" and b["label"]=="contrast"
  r=by[a["id"]];correct=a["prompt"]+a["forced"];wrong=b["prompt"]+b["forced"]
  assert correct==r["input_ids"] and a["text"]==r["target"] and len(wrong)<=512
  s=len(a["prompt"]);assert r["response_start"]<=s<len(correct) and s<len(wrong) and correct[-1]==wrong[-1]==120025
  pairs[r["id"]]=dict(correct=correct,wrong=wrong,start=s,denom=max(len(correct)-s,len(wrong)-s),kind=a["kind"])
 assert len(pairs)==4
 schedule=[];pool={d:sorted([r["id"] for r in rows if r["direction"]==d and r["id"] not in pairs]) for d in DIRS}
 cp={d:sorted([i for i in pairs if by[i]["direction"]==d]) for d in DIRS};assert [len(pool[d]) for d in DIRS]==[7,9] and all(len(cp[d])==2 for d in DIRS)
 for j in range(9):
  ids=[i for d in DIRS for i in (cp[d][j%2],pool[d][j%len(pool[d])])]
  assert len(set(ids))==4 and C.Counter(by[i]["direction"] for i in ids)=={d:2 for d in DIRS}
  schedule.append(ids)
 assert set(i for a in schedule for i in a)==set(by)
 O.mkdir(mode=0o700)
 z=dict(status="FROZEN_MATCHED_PATH_PILOT",rows=rows,pairs=pairs,schedule=schedule,steps=9,seed=127,lr=5e-5,arms=["ce","ce_path"],weights={"ce":0.0,"ce_path":.125},train_sha256=sha(p),calibration_sha256=data["files"]["calibration.json"],development_sha256=data["files"]["development.json"],i03_result_sha256=sha(D/"i03-task-path-v1/result.json"),anchor_sha256="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170",loss_sha256=sha(D/"path_loss.py"),limits="20 builder-confirmed train rows, 4 repeated canonical contrasts, 9 steps each, all 20 seen; small mechanism pilot not a production training corpus. Equal per-direction CE token mass; contrast term weight .125 per direction (=.25 total); same denominator for both path NLL sums; path length bias remains. Same wrong forwards/backward even zero coefficient for control. No new sweep or qualification.")
 assert z["loss_sha256"]=="0915cc080e7951293b015fc399c70ea7be0eec565eb92f644ada6b54f09baa52"
 print("PLAN",put(O/"plan.json",z),flush=True)
def run(ph):
 p=rd(O/"plan.json",ph);assert p["steps"]==len(p["schedule"])==9
 lease=rd(P.Path.home()/".cache/v100-shared-lease/lease.json");assert lease["project"]=="mt-pruning-platform" and lease["batch"]==lease["unit"]=="r32-i05-matched-path-v2" and lease["kind"]=="gpu"
 assert "/r32-i05-matched-path-v2.service" in P.Path("/proc/self/cgroup").read_text()
 import torch,numpy as np
 import torch.nn.functional as F
 sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
 torch.set_num_threads(4);torch.manual_seed(p["seed"]);torch.cuda.manual_seed_all(p["seed"]);assert torch.cuda.get_device_capability()==(7,0)
 lossmod=load(pin(D/"path_loss.py",p["loss_sha256"]),"path_loss")
 m=load(pin(BASE,"277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4"),"path_base")
 f=pin(FUS,p["anchor_sha256"]);rec=rd(D/"anchor-fusion-v1/receipt.json","9d5338193b9a24472dba17225dfba162d90a0a1d35f6f1560f45e2a87f462e97")
 bridge=rd(D/"i02-fusion-bridge-v1/result.json","1ef4de312e9ee898b0d3282d386f1ca334a91415b4a3820d36fca9f9c4d76153")
 merge=load(pin(R/"r30-k64-distill-v2/merge-v3.py","61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77"),"path_mapping")
 mapping={q["hf"]:q for q in merge.pairs()};assert len(mapping)==336
 reader=gguf.GGUFReader(f);ts={t.name:t for t in reader.tensors};assert len(ts)==766
 class FusionReader(m.Reader):
  def __init__(self):super().__init__();self.loaded={}
  def get(self,key):
   if key not in mapping:return super().get(key)
   q=mapping[key];t=ts[q["gg"]];a=np.array(t.data,copy=True)
   assert t.tensor_type==gguf.GGMLQuantizationType.F16 and a.dtype==np.float16
   h=hashlib.sha256(a.tobytes()).hexdigest();assert h==bridge["target_hashes"][q["gg"]]
   self.used.add(key);self.loaded[key]=h;return torch.from_numpy(a)
 old=m.QLinear
 class HybridLinear(old):
  def __init__(self,w,adapt=False,quant=True):super().__init__(w,adapt,False if adapt else quant)
 m.QLinear=HybridLinear
 r=FusionReader()
 try:
  model=m.Model(r);iv=m.inventory(model);assert len(r.loaded)==336 and len(r.used)==9649 and iv["routed_quantized_linear"]==9024
  params={n:v for n,v in model.named_parameters() if v.requires_grad};assert len(params)==672 and sum(v.numel() for v in params.values())==10076160
  mods=dict(model.named_modules())
  for q in mapping.values():
   w=mods[q["key"]];assert not w.quant and w.weight.dtype==torch.float16 and torch.count_nonzero(w.B).item()==0
   assert hashlib.sha256(w.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest()==bridge["target_hashes"][q["gg"]]
  initial={k:v.detach().cpu().clone() for k,v in params.items()};frozen={k:(v,v._version) for k,v in model.named_parameters() if not v.requires_grad}
  by={r["id"]:r for r in p["rows"]};assert len(by)==20
  # Returns total target CE and optional conditional suffix NLL from same forward.
  def terms(ids,start,suffix=None):
   t=torch.tensor([ids],device="cuda",dtype=torch.long);z=model(t)[0];a=F.cross_entropy(z[start-1:-1],t[0,start:],reduction="none");assert torch.isfinite(a).all().item()
   return a.sum(),None if suffix is None else a[suffix-start:].sum()
  receipts={}
  for arm in p["arms"]:
   out=O/arm;out.mkdir(mode=0o700)
   model.zero_grad(set_to_none=True)
   with torch.no_grad():
    for k,v in params.items():v.copy_(initial[k])
   assert all(torch.equal(v.detach().cpu(),initial[k]) for k,v in params.items())
   torch.manual_seed(p["seed"]);torch.cuda.manual_seed_all(p["seed"]);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
   opt=torch.optim.AdamW(list(params.values()),lr=p["lr"]);assert len(opt.state)==0
   with (out/"steps.jsonl").open("x") as log:
    for step,ids in enumerate(p["schedule"],1):
     assert len(ids)==4 and C.Counter(by[i]["direction"] for i in ids)=={d:2 for d in DIRS}
     counts={d:sum(len(by[i]["input_ids"])-by[i]["response_start"] for i in ids if by[i]["direction"]==d) for d in DIRS}
     opt.zero_grad(set_to_none=True);assert all(v.grad is None for v in params.values());stats={d:0. for d in DIRS};paths=[]
     for id in ids:
      row=by[id];d=row["direction"];s=row["response_start"];seq=row["input_ids"];pair=p["pairs"].get(id)
      if pair is None:
       ce,_=terms(seq,s);stats[d]+=float(ce.detach());(.5*ce/counts[d]).backward();del ce
       continue
      assert pair["correct"]==seq
      u=pair["start"];wrong=pair["wrong"]
      # Direct autograd: both checkpointed paths use the same gradient-enabled
      # forward. No detached forward/recompute approximation.
      ce,a=terms(seq,s,u);b,_=terms(wrong,u)
      margin=(b-a)/pair["denom"];pl=p["weights"][arm]*F.softplus(-margin)
      assert torch.isfinite(margin).item() and torch.isfinite(pl).item()
      stats[d]+=float(ce.detach())
      (.5*ce/counts[d]+pl).backward()
      coef=p["weights"][arm]*torch.sigmoid(-margin.detach())/pair["denom"]
      paths.append(dict(id=id,margin=float(margin.detach()),path_loss=float(pl.detach()),coefficient=float(coef),correct_nll=float(a.detach()),wrong_nll=float(b.detach()),denom=pair["denom"]))
      del ce,a,b,margin,pl,coef
     assert len(paths)==2 and all(v.grad is not None and torch.isfinite(v.grad).all().item() for v in params.values())
     grad=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(grad) and grad>0
     lr=p["lr"]*(step/2 if step<=2 else .1+.9*.5*(1+math.cos(math.pi*(step-2)/7)))
     for g in opt.param_groups:g["lr"]=lr
     opt.step();torch.cuda.synchronize();assert all(v._version==ver and v.grad is None for v,ver in frozen.values())
     z=dict(step=step,arm=arm,ids=ids,lr=lr,grad_norm=grad,ce={d:stats[d]/counts[d] for d in DIRS},tokens=counts,paths=paths,**m.mem());line=json.dumps(z,allow_nan=False);log.write(line+"\n");log.flush();print(line,flush=True)
   changed=sum(not torch.equal(v.detach().cpu(),initial[k]) for k,v in params.items());assert changed>0
   ck=out/"step-000009.pt";torch.save(dict(schema="r32-fusion-f16-target-bridge-v1",step=9,arm=arm,plan_sha256=ph,anchor_sha256=p["anchor_sha256"],adapters={k:v.detach().cpu() for k,v in params.items()},optimizer=opt.state_dict()),ck)
   check=torch.load(ck,map_location="cpu",weights_only=True);assert check["plan_sha256"]==ph and all(torch.equal(check["adapters"][k],v.detach().cpu()) for k,v in params.items())
   q=dict(checkpoint_sha256=sha(ck),steps_sha256=sha(out/"steps.jsonl"),changed_adapter_tensors=changed,peak=m.mem());receipts[arm]=q;put(out/"receipt.json",q);del opt,check
  print("COMPLETE",put(O/"complete.json",dict(status="ACTUAL_MATCHED_TWO_ARM_TRAINING_NOT_QUALITY",plan_sha256=ph,arms=receipts,inventory=iv,limits=p["limits"]+" Execution v2: direct joint autograd, no no-grad recomputation; plan unchanged.")),json.dumps(receipts),flush=True)
 finally:r.close()
if __name__=="__main__":
 if sys.argv[1]=="prepare":prepare()
 else:run(sys.argv[2])
