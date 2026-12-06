"""I64 exact I59 matched training on stored GGUF weights. No held consumption."""
import pathlib as P,hashlib,json,sys,importlib.util,math,collections
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=D/'i58-primary-cohort-v1';O=D/'i64-stored-direct-v1'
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
 unit='r32-i64-stored-direct-v1'
 lease=rd(P.Path.home()/'.cache/v100-shared-lease/lease.json');assert lease['project']=='mt-pruning-platform' and lease['batch']==lease['unit']==unit and lease['kind']=='gpu'
 assert '/'+unit+'.service' in P.Path('/proc/self/cgroup').read_text()
 import torch,numpy as np
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127);assert torch.cuda.get_device_capability()==(7,0)
 from i61_gguf_model import Store,Model
 import torch.nn.functional as TF
 prior=rd(D/'i59-primary-direct-v1/runtime-preflight.json','aabfcbc7882273bae77c8f7adb96834685457d21b393e293186b5eb3dbe5cd4b')
 assert sha(D/'i63-continuation-backward-v1/backward-result.json')=='9fb7cd3a4dbe81de1030d5bf6438d802769481936c2c15151beb19bd60361583'
 assert sha(D/'i63-nf4-continuation-v1/result.json')=='70641edafd1ede73c380dd9bbf01e461fe47c258565dd863d5996897865d4316'
 def digest(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
 def mem():return dict(allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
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
 O.mkdir(mode=0o700)
 save(O/'plan.json',dict(status='ACTUAL_I64_STORED_MATCHED_TRAINING_INPUT',input_sha256=PLAN,bridge_sha256=BRIDGE,model_sha256=MODEL,mask_sha256=MSHA,seed=127,steps=18,lr=5e-5,schedule=plan['schedule'],budget=plan['budget'],limits='Exact I59 schedule, per-row full response mean CE, same AdamW and clipping, exact initial adapter hashes. Only frozen representation and associated arithmetic differ. No held targets.'))
 st=Store(reader.tensors)
 try:
  model=Model(st,adapt=True).eval()
  assert st.bytes==11288874752 and len(st.used)==766
  iv=dict(stored_tensors=766,stored_payload_bytes=st.bytes,routed_quantized_banks=141)
  params={n:p for n,p in model.named_parameters() if p.requires_grad};assert len(params)==672 and sum(p.numel() for p in params.values())==10076160
  mods=dict(model.named_modules());target_hashes={};route_hashes={}
  for q in pairs:
   w=mods[q['key']];assert w.weight.dtype==torch.float16 and not w.weight.requires_grad and torch.count_nonzero(w.B).item()==0
   h=hashlib.sha256(w.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest();assert h==stat[q['gg']];target_hashes[q['gg']]=h
  for q in bridge['route']:
   l=int(q['hf'].split('.')[2]);moe=model.blocks[l].mlp
   p=moe.router if q['hf'].endswith('router.gate.weight') else moe.bias
   assert p.dtype==torch.float32 and not p.requires_grad
   h=hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest();assert h==q['sha256'];route_hashes[q['gg']]=h
  assert len(route_hashes)==94
  initial={k:p.detach().cpu().clone() for k,p in params.items()}
  initial_hashes={k:hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for k,v in initial.items()}
  assert initial_hashes==prior['initial_hashes'], 'I59 initialization mismatch'
  assert target_hashes==prior['target_hashes'] and route_hashes==prior['route_hashes']
  frozen={k:(p,p._version) for k,p in model.named_buffers()}
  assert len(frozen)==766 and all(not p.requires_grad for p,_ in frozen.values())
  frozen_hashes={k:digest(p) for k,(p,_) in frozen.items()}
  previous=rd(D/'i63-continuation-backward-v1/backward-result.json');assert frozen_hashes==previous['frozen_hashes']
  opt=torch.optim.AdamW(list(params.values()),lr=5e-5);assert len(opt.state)==0
  torch.cuda.reset_peak_memory_stats();terms=[]
  save(O/'runtime-preflight.json',dict(status='ACTUAL_I64_STORED_RUNTIME_IDENTITY_PASS',plan_sha256=sha(O/'plan.json'),inventory=iv,target_hashes=target_hashes,route_hashes=route_hashes,initial_hashes=initial_hashes,expert_keys=len(expected_expert),frozen_tensors=len(frozen),frozen_hashes=frozen_hashes,memory=mem()))
  print('RUNTIME_PREFLIGHT',sha(O/'runtime-preflight.json'),json.dumps(mem()),flush=True)
  for s in plan['schedule']:
   opt.zero_grad(set_to_none=True);assert all(p.grad is None for p in params.values())
   step=dict(step=s['step'],rows=[])
   for id,w in zip(s['ids'],s['weights']):
    row=by[id];ids=row['input_ids'];start=row['response_start']
    t=torch.tensor([ids],device='cuda'); x=model.hidden(t,grad=True)[:,start-1:-1]; z=model.logits(x); loss=TF.cross_entropy(z.reshape(-1,120832),t[:,start:].reshape(-1));assert torch.isfinite(loss).item()
    (loss*w).backward();step['rows'].append(dict(id=id,direction=row['direction'],role=row['role'],prompt_tokens=start,target_tokens=len(ids)-start,nll=float(loss.detach()),weight=w));del loss,t,x,z
   assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params.values())
   grad=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(grad) and grad>0
   opt.step();torch.cuda.synchronize();assert all(p._version==v and p.grad is None for p,v in frozen.values())
   step['grad_norm']=grad;step['peak']=mem();terms.append(step)
   # Durable step receipts, not checkpoint selection.
   with (O/'steps.jsonl').open('a') as j:j.write(json.dumps(step,allow_nan=False)+'\n');j.flush()
   print('STEP',json.dumps(step),flush=True)
  assert frozen_hashes=={k:digest(p) for k,(p,_) in frozen.items()} and sha(FUS)==MODEL
  changed=sum(not torch.equal(p.detach().cpu(),initial[k]) for k,p in params.items());assert changed>0
  ck=O/'step-000018.pt';torch.save(dict(schema='r32-primary-fusion-f16-target-bridge-v1',step=18,anchor_sha256=MODEL,mask_sha256=MSHA,adapters={k:p.detach().cpu() for k,p in params.items()},optimizer=opt.state_dict()),ck)
  ck2=torch.load(ck,map_location='cpu',weights_only=True);assert all(torch.equal(ck2['adapters'][k],p.detach().cpu()) for k,p in params.items())
  assert len(terms)==18
  save(O/'result.json',dict(status='ACTUAL_I64_STORED_MATCHED_OPTIMIZER_TERMINAL',plan_sha256=sha(O/'plan.json'),runtime_preflight_sha256=sha(O/'runtime-preflight.json'),target_hashes=target_hashes,route_hashes=route_hashes,initial_hashes=initial_hashes,inventory=iv,checkpoint_sha256=sha(ck),steps_sha256=sha(O/'steps.jsonl'),terms=terms,changed_adapter_tensors=changed,peak=mem(),frozen_hashes=frozen_hashes,limits='Actual 18 optimizer steps, 72 distinct admitted examples, checkpoint reload. Exact initial adapter and frozen identity. Not export or translation quality. No held labels consumed.'))
  print('RESULT',sha(O/'result.json'),json.dumps(dict(changed=changed,peak=mem())),flush=True)
 finally:del reader
if __name__=='__main__':main()
