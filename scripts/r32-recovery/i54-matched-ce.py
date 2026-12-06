"""I54 actual matched full-sequence CE; one variable: supervised error composition."""
import pathlib as P,hashlib,json,sys,importlib.util,math
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=D/'i54-functional-composition-v1'
BASE=R/'r29-k64-qlora-feas-v1/nf4-feasibility-v3.py';FUS=D/'anchor-fusion-v1/k64-q4mp.gguf'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,p;return p
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
def main():
 arm=sys.argv[1];assert arm in ('precision','ordinary');O=W/arm
 unit='r32-i54-train-'+arm
 lease=json.loads((P.Path.home()/'.cache/v100-shared-lease/lease.json').read_text());assert lease['project']=='mt-pruning-platform' and lease['batch']==lease['unit']==unit and lease['kind']=='gpu'
 assert '/'+unit+'.service' in P.Path('/proc/self/cgroup').read_text()
 import torch,numpy as np
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127);assert torch.cuda.get_device_capability()==(7,0)
 m=load(pin(BASE,'277a225bbbef723537da9d7be8184b3dc6efefde696f768cc9d447d1f023c7e4'),'bridge_base')
 f=pin(FUS,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
 receipt=json.loads(pin(D/'anchor-fusion-v1/receipt.json','9d5338193b9a24472dba17225dfba162d90a0a1d35f6f1560f45e2a87f462e97').read_text())
 merge=load(pin(R/'r30-k64-distill-v2/merge-v3.py','61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77'),'bridge_mapping')
 obj=load(pin(D/'i36_source_contrast.py','014d976aa6baac1551913c0d9a974efbb4b42241d849af4fd612cf419ce4e03f'),'full_ce')
 pairs=merge.pairs();assert len(pairs)==336
 mapping={q['hf']:q for q in pairs};stat={q['name']:q for q in receipt['stats']}
 reader=gguf.GGUFReader(f);ts={t.name:t for t in reader.tensors};assert len(ts)==766 and set(stat)=={q['gg'] for q in pairs}
 class FusionReader(m.Reader):
  def __init__(self):super().__init__();self.loaded={}
  def get(self,key):
   if key not in mapping:return super().get(key)
   q=mapping[key];t=ts[q['gg']];a=np.array(t.data,copy=True)
   assert t.tensor_type==gguf.GGMLQuantizationType.F16 and a.dtype==np.float16
   h=hashlib.sha256(a.tobytes()).hexdigest();assert h==stat[q['gg']]['sha256'] and np.isfinite(a).all()
   self.used.add(key);self.loaded[key]=h;return torch.from_numpy(a)
 old=m.QLinear
 class HybridLinear(old):
  def __init__(self,w,adapt=False,quant=True):super().__init__(w,adapt,False if adapt else quant)
 m.QLinear=HybridLinear
 planpath=pin(W/'train.json','8138e8cce39314ffbfe7d3f0c79f515e22a7760270e00f5fdde6c9140a15eaea')
 plan=json.loads(planpath.read_text());assert plan['status']=='I54_SCOPED_MATCHED_COMPOSITION_PLAN'
 assert plan['steps']==8 and plan['seed']==127 and plan['lr']==5e-5 and plan['weights']==[.25]*4
 assert len(plan['files'])==216 and all(sha(R/n)==h for n,h in plan['files'].items())
 by={r['id']:r for r in plan['rows']};assert len(by)==36
 key=arm+'_fit';schedule=plan['schedule'];assert len(schedule)==8
 for n,s in enumerate(schedule,1):
  assert s['step']==n
  for k in ('precision_fit','ordinary_fit','replay'):
   assert len(s[k])==2 and [by[i]['direction'] for i in s[k]]==['zh-my','my-zh'] and all(by[i]['role']==k for i in s[k])
 O.mkdir(mode=0o700)
 save(O/'plan.json',dict(arm=arm,input_sha256=sha(planpath),model_sha256=receipt['output_sha256'],base_sha256=sha(BASE),seed=127,steps=8,lr=5e-5,weights=plan['weights'],schedule=schedule,budget=plan['budget'][key],limits='One composition variable: fit row IDs, shared replay, per-row mean full CE. Same model start/optimizer/steps/weights; token budget not exact, NF4 routed bridge differs from MP deployment.'))
 r=FusionReader()
 try:
  model=m.Model(r);model.eval();iv=m.inventory(model);assert len(r.loaded)==336 and len(r.used)==9649 and iv['routed_quantized_linear']==9024
  params={n:p for n,p in model.named_parameters() if p.requires_grad};assert len(params)==672 and sum(p.numel() for p in params.values())==10076160
  mods=dict(model.named_modules());target_hashes={}
  for q in pairs:
   w=mods[q['key']];assert not w.quant and w.weight.dtype==torch.float16 and not w.weight.requires_grad and torch.count_nonzero(w.B).item()==0
   h=hashlib.sha256(w.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest();assert h==r.loaded[q['hf']];target_hashes[q['gg']]=h
  initial={k:p.detach().cpu().clone() for k,p in params.items()}
  initial_hashes={k:hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for k,v in initial.items()}
  frozen={k:(p,p._version) for k,p in model.named_parameters() if not p.requires_grad}
  opt=torch.optim.AdamW(list(params.values()),lr=5e-5);assert len(opt.state)==0
  torch.cuda.reset_peak_memory_stats();terms=[]
  for s in schedule:
   opt.zero_grad(set_to_none=True);assert all(p.grad is None for p in params.values())
   step=dict(step=s['step'],rows=[])
   for id in s[key]+s['replay']:
    row=by[id];ids=row['input_ids'];start=row['response_start']
    loss=obj.nll(model,ids[:start],ids[start:],'cuda');assert torch.isfinite(loss).item()
    (loss*.25).backward();step['rows'].append(dict(id=id,direction=row['direction'],prompt_tokens=start,target_tokens=len(ids)-start,nll=float(loss.detach()),weight=.25));del loss
   assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values())
   grad=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(grad) and grad>0
   opt.step();torch.cuda.synchronize();assert all(p._version==v and p.grad is None for p,v in frozen.values())
   step['grad_norm']=grad;step['peak']=m.mem();terms.append(step);print('STEP',json.dumps(step),flush=True)
  changed=sum(not torch.equal(p.detach().cpu(),initial[k]) for k,p in params.items());assert changed>0
  ck=O/'step-000008.pt';torch.save(dict(schema='r32-fusion-f16-target-bridge-v1',step=8,anchor_sha256=receipt['output_sha256'],adapters={k:p.detach().cpu() for k,p in params.items()},optimizer=opt.state_dict()),ck)
  ck2=torch.load(ck,map_location='cpu',weights_only=True);assert all(torch.equal(ck2['adapters'][k],p.detach().cpu()) for k,p in params.items())
  save(O/'result.json',dict(status='ACTUAL_I54_MATCHED_COMPOSITION_ARM',arm=arm,plan_sha256=sha(O/'plan.json'),target_hashes=target_hashes,initial_hashes=initial_hashes,inventory=iv,checkpoint_sha256=sha(ck),terms=terms,changed_adapter_tensors=changed,peak=m.mem(),limits='Actual 8 optimizer steps, checkpoint reload, not export/quality. No held or retention labels consumed.'))
  print('RESULT',sha(O/'result.json'),json.dumps(dict(changed=changed,peak=m.mem())),flush=True)
 finally:r.close()
if __name__=='__main__':main()
