"""I64 matched stored-GGUF terminal export; reuse signed-zero safe I59 logic."""
import pathlib as P,hashlib,json,sys,importlib.util,math,collections,shutil
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=D/'i58-primary-cohort-v1';O=D/'i64-stored-direct-v1';F=D/'i56-primary-transfer-v1/primary_fusion.gguf'
ANCHOR='14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'
MASK='0a819154c0306d3208220f05d8334d706cf99797964e014706a37c179207aefc'
PLAN='592708ab97a06cad5b3eb6381396a880653fe62ae55509f2ef7db812a4ef890a'
BRIDGE='c3105ba4f68b9bcd0fdde88f05a7cfa29b005f34ce8bb41cd5f0b76b9e8dc6ce'
RUNTIME=None
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,p
 return json.loads(p.read_text())
def validate_steps(plan,terms):
 by={r['id']:r for r in plan['rows']};assert len(by)==len(plan['rows'])==72
 assert len(terms)==len(plan['schedule'])==18
 used=[]
 for i,(s,a) in enumerate(zip(plan['schedule'],terms),1):
  assert s['step']==a['step']==i and [x['id'] for x in a['rows']]==s['ids'] and [x['weight'] for x in a['rows']]==s['weights']==[.25]*4
  assert math.isfinite(a['grad_norm']) and a['grad_norm']>0
  for x in a['rows']:
   r=by[x['id']];assert r['direction']==x['direction'] and r['role']==x['role'] and math.isfinite(x['nll'])
   assert x['prompt_tokens']==r['response_start'] and x['target_tokens']==len(r['input_ids'])-r['response_start']
   used.append(x['id'])
  assert collections.Counter(x['direction'] for x in a['rows'])=={'zh-my':2,'my-zh':2}
  assert collections.Counter(x['role'] for x in a['rows'])=={'fit':3,'replay':1}
 assert len(set(used))==72 and set(used)==set(by)
def preserve_zero_delta(w,zero,z,delta):
 import numpy as np
 assert w.dtype==zero.dtype==z.dtype==np.float16 and w.shape==zero.shape==z.shape==delta.shape
 assert np.isfinite(w).all() and np.isfinite(z).all() and np.isfinite(delta).all()
 mismatch=w.view(np.uint16)!=zero.view(np.uint16)
 assert np.all((w.view(np.uint16)[mismatch]==0x8000)&(zero.view(np.uint16)[mismatch]==0)), 'non-signed-zero no-op discrepancy'
 # Never arithmetically rewrite zero-delta positions, including negative zero.
 z=np.array(z,copy=True);mask=delta==0
 z.view(np.uint16)[mask]=w.view(np.uint16)[mask]
 assert np.array_equal(z.view(np.uint16)[mask],w.view(np.uint16)[mask])
 return z,int(mismatch.sum()),int(mask.sum())
def main():
 import numpy as np,torch
 torch.set_num_threads(2);assert not torch.cuda.is_available()
 assert shutil.disk_usage(O).free>=20*2**30
 plan=rd(W/'training-plan.json',PLAN);bridge=rd(W/'bridge-preflight.json',BRIDGE);runtime=sha(O/'runtime-preflight.json');rt=rd(O/'runtime-preflight.json',runtime)
 prior=rd(D/'i59-primary-direct-v1/runtime-preflight.json','aabfcbc7882273bae77c8f7adb96834685457d21b393e293186b5eb3dbe5cd4b')
 assert rt['initial_hashes']==prior['initial_hashes'] and rt['target_hashes']==prior['target_hashes'] and rt['route_hashes']==prior['route_hashes']
 rec=rd(O/'result.json');assert rec['status']=='ACTUAL_I64_STORED_MATCHED_OPTIMIZER_TERMINAL' and rec['runtime_preflight_sha256']==runtime
 p=rd(O/'plan.json',rec['plan_sha256']);assert p['input_sha256']==PLAN and p['bridge_sha256']==BRIDGE and p['model_sha256']==ANCHOR and p['mask_sha256']==MASK and p['schedule']==plan['schedule'] and p['steps']==18 and p['lr']==5e-5 and p['seed']==127
 assert rt['status']=='ACTUAL_I64_STORED_RUNTIME_IDENTITY_PASS' and rt['plan_sha256']==rec['plan_sha256'] and rt['target_hashes']==rec['target_hashes']==bridge['targets'] and rt['route_hashes']==rec['route_hashes']=={q['gg']:q['sha256'] for q in bridge['route']} and rt['initial_hashes']==rec['initial_hashes']
 assert rt['frozen_hashes']==rec['frozen_hashes'] and len(rt['frozen_hashes'])==766
 assert rt['expert_keys']==9024 and len(rt['target_hashes'])==336 and len(rt['route_hashes'])==94
 assert sha(O/'steps.jsonl')==rec['steps_sha256'] and list(map(json.loads,(O/'steps.jsonl').read_text().splitlines()))==rec['terms']
 validate_steps(plan,rec['terms'])
 ckpath=O/'step-000018.pt';assert sha(ckpath)==rec['checkpoint_sha256'] and sha(F)==ANCHOR
 ck=torch.load(ckpath,map_location='cpu',weights_only=True)
 assert ck['schema']=='r32-primary-fusion-f16-target-bridge-v1' and ck['step']==18 and ck['anchor_sha256']==ANCHOR and ck['mask_sha256']==MASK
 ad=ck['adapters'];assert len(ad)==672 and set(ad)==set(rec['initial_hashes']) and sum(x.numel() for x in ad.values())==10076160
 assert all(x.dtype==torch.float32 and torch.isfinite(x).all().item() for x in ad.values())
 assert sum(hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()!=rec['initial_hashes'][k] for k,x in ad.items())==rec['changed_adapter_tensors']>0
 opt=ck['optimizer'];assert len(opt['state'])==672 and len(opt['param_groups'])==1 and opt['param_groups'][0]['lr']==5e-5
 assert all(float(x['step'])==18 and torch.isfinite(x['exp_avg']).all().item() and torch.isfinite(x['exp_avg_sq']).all().item() for x in opt['state'].values())
 mp=R/'r30-k64-distill-v2/merge-v3.py';assert sha(mp)=='61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77'
 s=importlib.util.spec_from_file_location('mapping',mp);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 mapping=m.pairs();reader=gguf.GGUFReader(F);ts={t.name:t for t in reader.tensors}
 assert len(mapping)==336 and len(ts)==766 and set(ad)=={q['key']+v for q in mapping for v in ('.A','.B')}
 assert set(rec['target_hashes'])=={q['gg'] for q in mapping} and not set(rec['route_hashes'])&set(rec['target_hashes'])
 patch=O/'k64-q4mp.gguf';assert not patch.exists();digest=hashlib.sha256();source=hashlib.sha256();stats=[]
 with F.open('rb') as i,patch.open('xb') as o:
  def copy(n):
   assert n>=0
   while n:
    b=i.read(min(n,8<<20));assert b;source.update(b);digest.update(b);o.write(b);n-=len(b)
  for q in sorted(mapping,key=lambda q:ts[q['gg']].data_offset):
   t=ts[q['gg']];w=np.array(t.data,copy=True);assert w.dtype==np.float16 and t.tensor_type==gguf.GGMLQuantizationType.F16
   raw=w.tobytes();assert hashlib.sha256(raw).hexdigest()==rec['target_hashes'][q['gg']]
   a,b=ad[q['key']+'.A'],ad[q['key']+'.B'];assert tuple(w.shape)==(b.shape[0],a.shape[1]) and a.shape[0]==b.shape[1]==8
   v=torch.from_numpy(w).float();zero=(v+torch.zeros_like(v)).to(torch.float16).numpy();assert np.array_equal(zero,w)
   delta=(b.float()@a.float())*2.;z=(v+delta).to(torch.float16).numpy()
   z,negative_zero_count,zero_delta_count=preserve_zero_delta(w,zero,z,delta.numpy())
   payload=z.tobytes();assert len(payload)==len(raw)==t.n_bytes
   copy(int(t.data_offset)-i.tell());old=i.read(len(raw));assert old==raw;source.update(old);o.write(payload);digest.update(payload)
   stats.append(dict(name=q['gg'],offset=int(t.data_offset),length=len(raw),changed=int(np.count_nonzero(z!=w)),negative_zero_noop=negative_zero_count,zero_delta_preserved=zero_delta_count,sha256=hashlib.sha256(payload).hexdigest()))
  copy(F.stat().st_size-i.tell())
 assert source.hexdigest()==ANCHOR and sha(patch)==digest.hexdigest() and patch.stat().st_size==F.stat().st_size==11294002976
 ot={t.name:t for t in gguf.GGUFReader(patch).tensors};assert set(ot)==set(ts)
 changed={q['name']:q for q in stats};untouched=0
 for k,t in ot.items():
  assert (t.tensor_type,t.data.shape,t.data_offset,t.n_bytes)==(ts[k].tensor_type,ts[k].data.shape,ts[k].data_offset,ts[k].n_bytes)
  h=hashlib.sha256(memoryview(t.data).cast('B')).hexdigest()
  if k in changed:assert h==changed[k]['sha256']
  else:assert h==hashlib.sha256(memoryview(ts[k].data).cast('B')).hexdigest();untouched+=1
 assert untouched==430 and sum(q['changed'] for q in stats)>0 and sha(F)==ANCHOR
 result=dict(status='ACTUAL_I64_STORED_MATCHED_EXPORT',training_result_sha256=sha(O/'result.json'),anchor_sha256=ANCHOR,mask_sha256=MASK,checkpoint_sha256=rec['checkpoint_sha256'],output_sha256=digest.hexdigest(),output_bytes=patch.stat().st_size,targets=336,untouched=430,changed_elements=sum(q['changed'] for q in stats),negative_zero_noop=sum(q['negative_zero_noop'] for q in stats),zero_delta_preserved=sum(q['zero_delta_preserved'] for q in stats),stats=stats,limits='Exact Primary-Fusion F16 overlay of matched stored-GGUF training adapters. No quality claim until actual evaluation.')
 with (O/'export-result.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
 print('EXPORT',sha(O/'export-result.json'),json.dumps({k:v for k,v in result.items() if k!='stats'}),flush=True)
if __name__=='__main__':main()
