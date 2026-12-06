"""I63 fixed continuation fidelity and no-optimizer whole-model backward.
Reuse I58 actual journals and fit rows; no new labels or held targets in backward.
"""
import json, sys, pathlib as P, hashlib, time
from i61_full_bridge import R,D,MODEL,F,sha,rd,save,reference
W=D/'i58-primary-cohort-v1'
O=D/'i63-continuation-backward-v1'
def prepare():
 p=rd(D/'i61-full-gguf-bridge-v1/plan.json','0e8d756270df702d331351cc78d3dc67e272d7eb479f433aa07a804188193fa8')
 a=rd(W/'baseline-result.json','78cfaf53367ea09a5fb27a1e4b93a211df33b7c28fa923d53712e0ee3efc4f9e')
 j=R/'r32-i58-primary-baseline-v1/primary_fusion/runs.jsonl'
 assert sha(j)==a['metrics']['primary_fusion']['journal_sha256']
 old={r['id']:r for r in map(json.loads,j.read_text().splitlines()) if not r['repeat']}
 assert all(sha(R/n)==h for n,h in p['files'].items())
 rows=[]
 for r in p['rows']:
  v=old[r['id']]; t=v['raw_tokens']; assert v['model_sha256']==MODEL and len(t)>=5
  k=(len(t)-1)//2
  rows.append(dict(id=r['id'],direction=r['direction'],role=r['role'],prompt=r['prompt']+t[:k],first_token=t[k],prefix_length=k))
 train=rd(W/'training-plan.json')
 assert train['model_sha256']==MODEL
 fit=[]
 for d in ('zh-my','my-zh'):
  q=min((q for q in train['rows'] if q['direction']==d and q['role']=='fit'),key=lambda q:(len(q['input_ids']),q['id']))
  assert 1<=q['response_start']<len(q['input_ids']) and q['id'] not in {r['id'] for r in rows}
  fit.append({k:q[k] for k in ('id','direction','input_ids','response_start')})
 O.mkdir(mode=0o700)
 with (O/'inputs.txt').open('x') as f:
  f.write(str(len(rows))+'\n')
  for r in rows:f.write(f"{len(r['prompt'])} 1\n"+' '.join(map(str,r['prompt']+[r['first_token']]))+'\n')
 save(O/'plan.json',dict(rows=rows,fit=fit,model_sha256=MODEL,inputs_sha256=sha(O/'inputs.txt'),training_plan_sha256=sha(W/'training-plan.json'),source_plan_sha256=sha(D/'i61-full-gguf-bridge-v1/plan.json'),files=p['files'],journal_sha256=sha(j),limits='Fixed midpoint of original deployed continuation; shortest already selected fit row per direction; no optimizer, no new quality gate.'))
 print('PLAN',sha(O/'plan.json'),[(r['id'],r['prefix_length']) for r in rows],[(r['id'],len(r['input_ids'])) for r in fit],flush=True)
def run():
 import torch,numpy as np
 import torch.nn.functional as TF
 from i61_gguf_model import Store,Model
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 p=rd(O/'plan.json')
 assert p['model_sha256']==MODEL and sha(F)==MODEL and sha(O/'inputs.txt')==p['inputs_sha256'] and sha(W/'training-plan.json')==p['training_plan_sha256']
 assert all(sha(R/n)==h for n,h in p['files'].items())
 lease=rd(P.Path.home()/'.cache/v100-shared-lease/lease.json')
 assert lease['project']=='mt-pruning-platform' and lease['batch']==lease['unit']=='r32-i63-stored-backward-v1' and lease['kind']=='gpu'
 assert torch.cuda.get_device_capability()==(7,0)
 torch.manual_seed(127);torch.cuda.manual_seed_all(127);torch.set_num_threads(2)
 st=Store(gguf.GGUFReader(F).tensors);m=Model(st,adapt=True).eval()
 params=dict(m.named_parameters());bufs=dict(m.named_buffers())
 assert len(params)==672 and sum(v.numel() for v in params.values())==10076160
 assert all(v.requires_grad for v in params.values()) and all(not v.requires_grad for v in bufs.values())
 assert st.bytes==11288874752==sum(v.numel()*v.element_size() for v in bufs.values())
 def digest(v):return hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
 def hashes(xs):return {k:digest(v) for k,v in xs.items()}
 before=hashes(bufs);pb=hashes(params)
 assert all(torch.count_nonzero(v).item()==0 for k,v in params.items() if k.endswith('.B'))
 torch.cuda.reset_peak_memory_stats()
 rows=[];files={}
 with torch.no_grad():
  for i,q in enumerate(p['rows']):
   native=O/'native'/f'{i}-0.bin'; ref=torch.from_numpy(reference(native,len(q['prompt'])))
   z=m(torch.tensor([q['prompt']],device='cuda'))[0,0].cpu()
   assert z.shape==(120832,) and torch.isfinite(z).all()
   a=ref.double().log_softmax(-1);b=z.double().log_softmax(-1)
   f=O/f'{i}-logits.npy'
   with f.open('xb') as h:np.save(h,z.numpy(),allow_pickle=False)
   files[f.name]=sha(f);files[str(native.relative_to(O))]=sha(native)
   row=dict(id=q['id'],direction=q['direction'],role=q['role'],prefix_length=q['prefix_length'],deployed_token=q['first_token'],native_top1=int(ref.argmax()),stored_top1=int(z.argmax()),native_kl=float((a.exp()*(a-b)).sum()),top32_overlap=len(set(ref.topk(32).indices.tolist())&set(z.topk(32).indices.tolist())))
   rows.append(row);print('CONTINUATION',json.dumps(row),flush=True)
 save(O/'continuation-result.json',dict(rows=rows,files=files,plan_sha256=sha(O/'plan.json'),model_sha256=MODEL,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
 print('CONTINUATION_RESULT',sha(O/'continuation-result.json'),flush=True)
 backward=[]
 for q in p['fit']:
  m.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();start=time.monotonic()
  t=torch.tensor([q['input_ids']],device='cuda')
  x=m.hidden(t,grad=True)[:,q['response_start']-1:-1]
  z=m.logits(x);target=t[:,q['response_start']:]
  loss=TF.cross_entropy(z.reshape(-1,120832),target.reshape(-1));assert torch.isfinite(loss)
  loss.backward()
  assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in params.values())
  assert all(v.grad is None for v in bufs.values())
  nz=sum(torch.count_nonzero(v.grad).item()>0 for k,v in params.items() if k.endswith('.B'))
  assert nz>0 and all(torch.count_nonzero(v.grad).item()==0 for k,v in params.items() if k.endswith('.A'))
  row=dict(id=q['id'],direction=q['direction'],tokens=t.numel(),target_tokens=target.numel(),loss=float(loss.detach()),finite_adapter_grads=len(params),nonzero_B=nz,seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
  backward.append(row);print('BACKWARD',json.dumps(row),flush=True)
  del t,x,z,target,loss
 assert before==hashes(bufs) and pb==hashes(params) and sha(F)==MODEL
 save(O/'backward-result.json',dict(rows=backward,plan_sha256=sha(O/'plan.json'),model_sha256=MODEL,frozen_buffers=len(bufs),adapter_parameters=len(params),frozen_hashes=before,adapter_hashes=pb,optimizer_steps=0,limits='Two shortest preselected fit rows, full response CE, no optimizer; zero B initialization means zero A gradients expected. No training quality claim.'))
 print('BACKWARD_RESULT',sha(O/'backward-result.json'),flush=True)
if __name__=='__main__':{'prepare':prepare,'run':run}[sys.argv[1]]()
