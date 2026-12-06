"""I59 actual direct-Primary-mask adaptation; fixed admitted I58 plan, no held consumption."""
import pathlib as P,hashlib,json,sys,importlib.util,math,collections
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=D/'i58-primary-cohort-v1';O=D/'i59-primary-direct-v1'
BASE=R/'r29-k64-qlora-feas-v1/nf4-feasibility-v3.py';FUS=D/'i56-primary-transfer-v1/primary_fusion.gguf'
MODEL='14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'
MASK=R/'r31-k64-small-v1/mask-primary-K64-v2.json';MSHA='0a819154c0306d3208220f05d8334d706cf99797964e014706a37c179207aefc'
PLAN='592708ab97a06cad5b3eb6381396a880653fe62ae55509f2ef7db812a4ef890a'
BRIDGE='c3105ba4f68b9bcd0fdde88f05a7cfa29b005f34ce8bb41cd5f0b76b9e8dc6ce'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,p;return p
def rd(p,h=None):
 if h:pin(p,h)
 return json.loads(p.read_text())
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
def main():
 unit='r32-i59-primary-direct-v1'
 lease=rd(P.Path.home()/'.cache/v100-shared-lease/lease.json');assert lease['project']=='mt-pruning-platform' and lease['batch']==lease['unit']==unit and lease['kind']=='gpu'
 assert '/'+unit+'.service' in P.Path('/proc/self/cgroup').read_text()
 import torch,numpy as np
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127);assert torch.cuda.get_device_capability()==(7,0)
 m=load(pin(BASE,'277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4'),'bridge_base')
 f=pin(FUS,MODEL);mask=rd(MASK,MSHA);bridge=rd(W/'bridge-preflight.json',BRIDGE)
 assert bridge['status']=='PASS_PRIMARY_MASK_ROUTE_AND_TARGET_CPU_BRIDGE_PREFLIGHT' and bridge['model_sha256']==MODEL and bridge['mask_sha256']==MSHA
 plan=rd(W/'training-plan.json',PLAN);assert plan['status']=='ADMITTED_SCOPED_PRIMARY_DIRECT_MASK_ADAPTATION_PILOT'
 assert (plan['model_sha256'],plan['mask_sha256'],plan['bridge_sha256'],plan['seed'],plan['steps'],plan['lr'])==(MODEL,MSHA,BRIDGE,127,18,5e-5)
 for n,k in [('cohort.json','cohort_sha256'),('baseline-result.json','baseline_sha256'),('target-verdicts.json','target_verdict_sha256'),('baseline-verdicts.json','baseline_verdict_sha256')]:pin(W/n,plan[k])
 by={r['id']:r for r in plan['rows']};assert len(by)==len(plan['rows'])==72
 assert collections.Counter((r['direction'],r['role']) for r in by.values())=={('zh-my','fit'):27,('my-zh','fit'):27,('zh-my','replay'):9,('my-zh','replay'):9}
 assert len({r['article'] for r in by.values()})==72
 held={r['id'] for r in rd(W/'baseline-verdicts.json')['rows']};assert not held&set(by)
 assert len(plan['schedule'])==18 and [i for s in plan['schedule'] for i in s['ids']]==[r['id'] for r in plan['rows']]
 assert set(i for s in plan['schedule'] for i in s['ids'])==set(by)
 for s in plan['schedule']:
  assert len(s['ids'])==4 and s['weights']==[.25]*4 and collections.Counter(by[i]['direction'] for i in s['ids'])=={'zh-my':2,'my-zh':2} and collections.Counter(by[i]['role'] for i in s['ids'])=={'fit':3,'replay':1}
 for r in by.values():
  assert hashlib.sha256(r['source'].encode()).hexdigest()==r['source_sha256'] and hashlib.sha256(r['target'].encode()).hexdigest()==r['target_sha256'] and 0<r['response_start']<len(r['input_ids'])<=384 and r['input_ids'][-1]==120025
 merge=load(pin(R/'r30-k64-distill-v2/merge-v3.py','61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77'),'bridge_mapping')
 obj=load(pin(D/'i36_source_contrast.py','014d976aa6baac1551913c0d9a974efbb4b42241d849af4fd612cf419ce4e03f'),'full_ce')
 pairs=merge.pairs();assert len(pairs)==336
 mapping={q['hf']:q for q in pairs};stat=bridge['targets'];assert set(stat)=={q['gg'] for q in pairs}
 reader=gguf.GGUFReader(f);ts={t.name:t for t in reader.tensors};assert len(ts)==766
 expected_expert={q['hf'] for q in bridge['expert_source_keys']};assert len(expected_expert)==9024
 class PrimaryReader(m.Reader):
  def __init__(self):
   # Reuse original architecture and HF index validation. Replace only the mask
   # AFTER validating the exact fixed Primary mask and actual deployment receipt.
   super().__init__();self.mask=mask;self.loaded={}
  def get(self,key):
   if '.experts.' in key:assert key in expected_expert,key
   if key not in mapping:return super().get(key)
   q=mapping[key];t=ts[q['gg']];a=np.array(t.data,copy=True)
   assert t.tensor_type==gguf.GGMLQuantizationType.F16 and a.dtype==np.float16
   h=hashlib.sha256(a.tobytes()).hexdigest();assert h==stat[q['gg']] and np.isfinite(a).all()
   self.used.add(key);self.loaded[key]=h;return torch.from_numpy(a)
 old=m.QLinear
 class HybridLinear(old):
  def __init__(self,w,adapt=False,quant=True):super().__init__(w,adapt,False if adapt else quant)
 m.QLinear=HybridLinear
 O.mkdir(mode=0o700)
 save(O/'plan.json',dict(status='ACTUAL_PRIMARY_DIRECT_TRAINING_INPUT',input_sha256=PLAN,bridge_sha256=BRIDGE,model_sha256=MODEL,mask_sha256=MSHA,base_sha256=sha(BASE),seed=127,steps=18,lr=5e-5,schedule=plan['schedule'],budget=plan['budget'],limits='One pass 72 different reviewed rows, full sequence per-example mean CE. Direct Primary mask, actual F16 targets, frozen original HF experts in NF4 not deployment Q4_K. No held labels consumed. Zero-update actual Primary-Fusion comparison; not isolated mask-vs-data causality.'))
 r=PrimaryReader()
 try:
  model=m.Model(r);model.eval();iv=m.inventory(model)
  assert r.mask==mask and len(r.loaded)==336 and len(r.used)==9649 and {k for k in r.used if '.experts.' in k}==expected_expert and iv['routed_quantized_linear']==9024
  params={n:p for n,p in model.named_parameters() if p.requires_grad};assert len(params)==672 and sum(p.numel() for p in params.values())==10076160
  mods=dict(model.named_modules());target_hashes={};route_hashes={}
  for q in pairs:
   w=mods[q['key']];assert not w.quant and w.weight.dtype==torch.float16 and not w.weight.requires_grad and torch.count_nonzero(w.B).item()==0
   h=hashlib.sha256(w.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest();assert h==r.loaded[q['hf']];target_hashes[q['gg']]=h
  for q in bridge['route']:
   l=int(q['hf'].split('.')[2]);moe=model.blocks[l].mlp
   p=moe.router if q['hf'].endswith('router.gate.weight') else moe.bias
   assert p.dtype==torch.float32 and not p.requires_grad
   h=hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest();assert h==q['sha256'];route_hashes[q['gg']]=h
  assert len(route_hashes)==94
  initial={k:p.detach().cpu().clone() for k,p in params.items()}
  initial_hashes={k:hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for k,v in initial.items()}
  frozen={k:(p,p._version) for k,p in model.named_parameters() if not p.requires_grad}
  opt=torch.optim.AdamW(list(params.values()),lr=5e-5);assert len(opt.state)==0
  torch.cuda.reset_peak_memory_stats();terms=[]
  save(O/'runtime-preflight.json',dict(status='ACTUAL_PRIMARY_RUNTIME_IDENTITY_PASS',plan_sha256=sha(O/'plan.json'),inventory=iv,target_hashes=target_hashes,route_hashes=route_hashes,initial_hashes=initial_hashes,expert_keys=len(expected_expert),frozen_tensors=len(frozen),memory=m.mem()))
  print('RUNTIME_PREFLIGHT',sha(O/'runtime-preflight.json'),json.dumps(m.mem()),flush=True)
  for s in plan['schedule']:
   opt.zero_grad(set_to_none=True);assert all(p.grad is None for p in params.values())
   step=dict(step=s['step'],rows=[])
   for id,w in zip(s['ids'],s['weights']):
    row=by[id];ids=row['input_ids'];start=row['response_start']
    loss=obj.nll(model,ids[:start],ids[start:],'cuda');assert torch.isfinite(loss).item()
    (loss*w).backward();step['rows'].append(dict(id=id,direction=row['direction'],role=row['role'],prompt_tokens=start,target_tokens=len(ids)-start,nll=float(loss.detach()),weight=w));del loss
   assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values())
   grad=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(grad) and grad>0
   opt.step();torch.cuda.synchronize();assert all(p._version==v and p.grad is None for p,v in frozen.values())
   step['grad_norm']=grad;step['peak']=m.mem();terms.append(step)
   # Durable step receipts, not checkpoint selection.
   with (O/'steps.jsonl').open('a') as j:j.write(json.dumps(step,allow_nan=False)+'\n');j.flush()
   print('STEP',json.dumps(step),flush=True)
  changed=sum(not torch.equal(p.detach().cpu(),initial[k]) for k,p in params.items());assert changed>0
  ck=O/'step-000018.pt';torch.save(dict(schema='r32-primary-fusion-f16-target-bridge-v1',step=18,anchor_sha256=MODEL,mask_sha256=MSHA,adapters={k:p.detach().cpu() for k,p in params.items()},optimizer=opt.state_dict()),ck)
  ck2=torch.load(ck,map_location='cpu',weights_only=True);assert all(torch.equal(ck2['adapters'][k],p.detach().cpu()) for k,p in params.items())
  assert len(terms)==18
  save(O/'result.json',dict(status='ACTUAL_I59_PRIMARY_DIRECT_OPTIMIZER_TERMINAL',plan_sha256=sha(O/'plan.json'),runtime_preflight_sha256=sha(O/'runtime-preflight.json'),target_hashes=target_hashes,route_hashes=route_hashes,initial_hashes=initial_hashes,inventory=iv,checkpoint_sha256=sha(ck),steps_sha256=sha(O/'steps.jsonl'),terms=terms,changed_adapter_tensors=changed,peak=m.mem(),limits='Actual 18 optimizer steps, 72 distinct admitted examples, checkpoint reload. Not export or translation quality. No held labels consumed.'))
  print('RESULT',sha(O/'result.json'),json.dumps(dict(changed=changed,peak=m.mem())),flush=True)
 finally:r.close()
if __name__=='__main__':main()
