"""D03 matched full-CE versus fact-span + nonspan self-distillation.
Exact stored Fusion anchor, one pass per arm, same initial adapters and replay.
Coarsened KL is exact for selected top32 plus aggregate tail (clamped for numerics).
"""
import collections as C,hashlib,json,math,pathlib as P,sys
import torch
import torch.nn.functional as F
import r33_evidence_import as base
R=base.R;D=base.D;O=R/'r33-evidence-v1/d03-fact-distill-v1'
UNIT='r33-d03-fact-distill-v1';MODEL=D/'anchor-fusion-v1/k64-q4mp.gguf'
def teacher_partition(z,k=32):
 vals,ix=z.float().topk(k,dim=-1)
 logp=vals-z.float().logsumexp(-1,keepdim=True)
 top=logp.exp();tail=(1-top.sum(-1,keepdim=True)).clamp_min(1e-7)
 p=torch.cat((top,tail),-1);p=p/p.sum(-1,keepdim=True)
 return ix,p
def partition_kl(z,ix,p):
 z=z.float();q=(z.gather(-1,ix)-z.logsumexp(-1,keepdim=True)).exp()
 q=torch.cat((q,(1-q.sum(-1,keepdim=True)).clamp_min(1e-7)),-1)
 q=q/q.sum(-1,keepdim=True)
 return (p*(p.clamp_min(1e-30).log()-q.clamp_min(1e-30).log())).sum(-1)
def loss_terms(z,t,ix,p,fact,role,arm):
 ce=F.cross_entropy(z,t,reduction='none');full=ce.mean()
 if role=='replay':
  kl=partition_kl(z,ix,p).mean();return .25*full+kl,full,None,kl
 assert fact.any() and (~fact).any()
 if arm=='ce':return full,full,ce[fact].mean(),None
 assert arm=='fact'
 span=ce[fact].mean();kl=partition_kl(z[~fact],ix[~fact],p[~fact]).mean()
 return .5*full+.5*span+.25*kl,full,span,kl
def digest(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def main(pin):
 p=base.js(O/'training-plan.json',pin);assert p['status']=='ADMITTED_SCOPED_D03_FACT_POSITION_MATCHED_PILOT' and p['anchor_sha256']==base.PINS['fusion'] and p['mask_sha256']==base.PINS['mask']
 assert p['steps']==7 and p['seed']==127 and p['lr']==5e-5 and p['arms']==['ce','fact']
 assert base.sha(MODEL)==p['anchor_sha256'] and base.sha(R/'r28-mask-design/out/mask-robust64.json')==p['mask_sha256']
 assert base.sha(D/'i61_gguf_model.py')=='a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35'
 assert base.sha(D/'i60_gguf_linear.py')=='f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6'
 lease=base.js(P.Path.home()/'.cache/v100-shared-lease/lease.json');assert lease['project']=='mt-pruning-platform' and lease['batch']==lease['unit']==UNIT and lease['kind']=='gpu' and '/'+UNIT+'.service' in P.Path('/proc/self/cgroup').read_text()
 assert torch.cuda.get_device_capability()==(7,0)
 torch.set_num_threads(4);torch.manual_seed(127);torch.cuda.manual_seed_all(127)
 sys.path.insert(0,str(D));sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'))
 import gguf
 from i61_gguf_model import Store,Model
 reader=gguf.GGUFReader(MODEL);store=Store(reader.tensors);model=Model(store,adapt=True).eval()
 assert len(store.used)==766 and store.bytes==11288874752
 params={n:v for n,v in model.named_parameters() if v.requires_grad};assert len(params)==672 and sum(v.numel() for v in params.values())==10076160
 initial={n:v.detach().cpu().clone() for n,v in params.items()};ih={n:digest(v) for n,v in initial.items()}
 frozen={n:(v,v._version) for n,v in model.named_buffers()};assert len(frozen)==766 and all(not v.requires_grad for v,_ in frozen.values())
 fh={n:digest(v) for n,(v,_) in frozen.items()}
 by={x['id']:x for x in p['rows']};assert len(by)==26 and C.Counter((x['direction'],x['role']) for x in by.values())=={(d,k):n for d in ('zh-my','my-zh') for k,n in [('fit',10),('replay',3)]}
 assert sorted(i for b in p['schedule'] for i in b['ids'])==sorted(by)
 assert all(len(set(s['ids']))==len(s['ids']) and s['weights']==[1/len(s['ids'])]*len(s['ids']) and sum(by[i]['direction']=='zh-my' for i in s['ids'])==len(s['ids'])//2 for s in p['schedule'])
 def logits(row,grad):
  ids=row['input_ids'];start=row['response_start'];assert base.textsha(row['source'])==row['source_sha256'] and base.textsha(row['target'])==row['target_sha256'] and ids[-1]==120025 and 0<start<len(ids)<=512
  t=torch.tensor([ids],device='cuda');h=model.hidden(t,grad=grad)[:,start-1:-1];z=model.logits(h).reshape(-1,120832);return z,t[0,start:]
 def mem():return dict(allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
 anchor={}
 torch.cuda.reset_peak_memory_stats()
 with torch.no_grad():
  for i,row in by.items():
   z,t=logits(row,False);ix,pr=teacher_partition(z);assert torch.isfinite(pr).all() and torch.allclose(pr.sum(-1),torch.ones_like(pr[:,0]),atol=2e-6)
   anchor[i]=(ix.cpu(),pr.cpu());del z,t,ix,pr
   print('ANCHOR',i,mem(),flush=True)
 cache=O/'anchor-top32.pt';assert not cache.exists();torch.save(anchor,cache)
 pre=base.dump(O/'runtime-preflight.json',dict(status='ACTUAL_D03_ANCHOR_AND_INITIAL_IDENTITY',plan_sha256=pin,anchor_sha256=p['anchor_sha256'],initial_hashes=ih,frozen_hashes=fh,anchor_cache_sha256=base.sha(cache),rows=len(anchor),memory=mem(),limits='Same exact stored anchor weights, explicit PyTorch forward not operation-exact native GGML. Top32+tail partition on same teacher-forced prefixes.'))
 print('PREFLIGHT',pre,flush=True)
 for arm in p['arms']:
  with torch.no_grad():
   for n,v in params.items():v.copy_(initial[n].to(v.device));v.grad=None
  assert ih=={n:digest(v) for n,v in params.items()}
  opt=torch.optim.AdamW(list(params.values()),lr=p['lr']);assert not opt.state
  out=O/arm;out.mkdir(mode=0o700);steps=[]
  torch.cuda.reset_peak_memory_stats()
  for s in p['schedule']:
   opt.zero_grad(set_to_none=True);terms=[]
   for id,w in zip(s['ids'],s['weights']):
    row=by[id];z,t=logits(row,True);ix,pr=(a.cuda() for a in anchor[id]);assert z.shape[0]==ix.shape[0]==pr.shape[0]
    fact=torch.zeros(len(t),device='cuda',dtype=torch.bool);fact[row['fact_positions']]=True
    loss,ce,span,kl=loss_terms(z,t,ix,pr,fact,row['role'],arm)
    assert torch.isfinite(loss).item();(w*loss).backward()
    terms.append(dict(id=id,direction=row['direction'],role=row['role'],weight=w,loss=float(loss.detach()),ce=float(ce.detach()),fact_ce=None if span is None else float(span.detach()),kl=None if kl is None else float(kl.detach()),target_tokens=len(t),fact_tokens=int(fact.sum().item())))
    del z,t,ix,pr,fact,loss,ce,span,kl
   assert all(v.grad is not None and torch.isfinite(v.grad).all().item() for v in params.values())
   norm=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.));assert math.isfinite(norm) and norm>0
   opt.step();torch.cuda.synchronize();assert all(v._version==n and v.grad is None for v,n in frozen.values())
   a=dict(step=s['step'],rows=terms,grad_norm=norm,memory=mem());steps.append(a)
   with (out/'steps.jsonl').open('a') as j:j.write(json.dumps(a,allow_nan=False)+'\n');j.flush()
   print('STEP',arm,json.dumps(a),flush=True)
  assert fh=={n:digest(v) for n,(v,_) in frozen.items()}
  ck=out/'checkpoint.pt';ad={n:v.detach().cpu().clone() for n,v in params.items()}
  changed=sum(not torch.equal(v,initial[n]) for n,v in ad.items());assert changed>0
  torch.save(dict(schema='r33-stored-fusion-fact-distill-v1',arm=arm,step=7,anchor_sha256=p['anchor_sha256'],mask_sha256=p['mask_sha256'],plan_sha256=pin,adapters=ad,optimizer=opt.state_dict()),ck)
  reread=torch.load(ck,map_location='cpu',weights_only=True);assert all(torch.equal(reread['adapters'][n],v) for n,v in ad.items())
  h=base.dump(out/'result.json',dict(status='ACTUAL_D03_ARM_OPTIMIZER_TERMINAL',arm=arm,plan_sha256=pin,preflight_sha256=pre,checkpoint_sha256=base.sha(ck),steps_sha256=base.sha(out/'steps.jsonl'),steps=len(steps),rows=26,changed_adapter_tensors=changed,initial_hashes=ih,frozen_hashes=fh,memory=mem(),limits='Actual one-pass matched optimizer, not physical export or translation quality.'))
  print('ARM_RESULT',arm,h,changed,mem(),flush=True);del opt,ad,reread
 assert base.sha(MODEL)==p['anchor_sha256']
 h=base.dump(O/'training-complete.json',dict(status='ACTUAL_D03_MATCHED_TRAINING_COMPLETE',plan_sha256=pin,preflight_sha256=pre,arms={a:base.sha(O/a/'result.json') for a in p['arms']},limits='Actual two arms completed; physical merge and real held/retention evaluation required.'))
 print('TRAINING_COMPLETE',h,flush=True)
if __name__=='__main__':assert len(sys.argv)==2;main(sys.argv[1])
