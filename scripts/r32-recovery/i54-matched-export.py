"""I54 verify matched terminal, export both exact Fusion overlays (CPU only)."""
import pathlib as P,hashlib,json,sys,importlib.util,math
import numpy as np,torch
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=D/'i54-functional-composition-v1';F=D/'anchor-fusion-v1/k64-q4mp.gguf'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,p;return p
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
def main():
 arm=sys.argv[1];assert arm in ('precision','ordinary');O=W/arm
 torch.set_num_threads(2)
 plan=json.loads(pin(W/'train.json','8138e8cce39314ffbfe7d3f0c79f515e22a7760270e00f5fdde6c9140a15eaea').read_text())
 by={r['id']:r for r in plan['rows']};assert len(by)==36
 results={};plans={}
 for k in ('precision','ordinary'):
  d=W/k;r=json.loads((d/'result.json').read_text());p=json.loads(pin(d/'plan.json',r['plan_sha256']).read_text())
  assert r['status']=='ACTUAL_I54_MATCHED_COMPOSITION_ARM' and r['arm']==p['arm']==k and r['changed_adapter_tensors']>0
  assert p['input_sha256']==sha(W/'train.json') and p['schedule']==plan['schedule'] and p['steps']==8 and p['seed']==127 and p['lr']==5e-5 and p['weights']==[.25]*4
  assert p['budget']==plan['budget'][k+'_fit'] and len(r['terms'])==8
  assert p['model_sha256']=='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
  for s,a in zip(plan['schedule'],r['terms']):
   assert s['step']==a['step'] and [x['id'] for x in a['rows']]==s[k+'_fit']+s['replay']
   assert math.isfinite(a['grad_norm']) and a['grad_norm']>0
   for x in a['rows']:
    row=by[x['id']];assert row['role'] in (k+'_fit','replay') and math.isfinite(x['nll']) and x['weight']==.25
    assert x['prompt_tokens']==row['response_start'] and x['target_tokens']==len(row['input_ids'])-row['response_start']
  pin(d/'step-000008.pt',r['checkpoint_sha256']);results[k]=r;plans[k]={n:v for n,v in p.items() if n not in ('arm','budget')}
 assert plans['precision']==plans['ordinary']
 assert results['precision']['target_hashes']==results['ordinary']['target_hashes'] and results['precision']['initial_hashes']==results['ordinary']['initial_hashes']
 assert results['precision']['checkpoint_sha256']!=results['ordinary']['checkpoint_sha256']
 rec=results[arm];ck=torch.load(pin(O/'step-000008.pt',rec['checkpoint_sha256']),map_location='cpu',weights_only=True)
 assert ck['schema']=='r32-fusion-f16-target-bridge-v1' and ck['step']==8
 assert ck['anchor_sha256']==plans['precision']['model_sha256'];pin(F,ck['anchor_sha256'])
 ad=ck['adapters'];assert all(torch.isfinite(x).all().item() for x in ad.values())
 p=pin(R/'r30-k64-distill-v2/merge-v3.py','61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77')
 s=importlib.util.spec_from_file_location('mapping',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 mapping=m.pairs();reader=gguf.GGUFReader(F);ts={t.name:t for t in reader.tensors}
 assert len(mapping)==336 and len(ts)==766 and set(ad)=={q['key']+v for q in mapping for v in ('.A','.B')}
 patch=O/'k64-q4mp.gguf';assert not patch.exists();digest=hashlib.sha256();source=hashlib.sha256();stats=[]
 with F.open('rb') as i,patch.open('xb') as o:
  def copy(n):
   assert n>=0
   while n:
    b=i.read(min(n,8<<20));assert b;source.update(b);digest.update(b);o.write(b);n-=len(b)
  for q in sorted(mapping,key=lambda q:ts[q['gg']].data_offset):
   t=ts[q['gg']];w=np.array(t.data,copy=True);assert w.dtype==np.float16
   raw=w.tobytes();assert hashlib.sha256(raw).hexdigest()==rec['target_hashes'][q['gg']]
   a,b=ad[q['key']+'.A'],ad[q['key']+'.B'];assert tuple(w.shape)==(b.shape[0],a.shape[1])
   v=torch.from_numpy(w).float();zero=(v+torch.zeros_like(v)).to(torch.float16).numpy();assert np.array_equal(zero,w)
   delta=(b.float()@a.float())*2.
   z=w if torch.count_nonzero(delta).item()==0 else (v+delta).to(torch.float16).numpy();assert np.isfinite(z).all()
   payload=z.tobytes();assert len(payload)==len(raw)==t.n_bytes
   copy(int(t.data_offset)-i.tell());old=i.read(len(raw));assert old==raw;source.update(old);o.write(payload);digest.update(payload)
   stats.append(dict(name=q['gg'],offset=int(t.data_offset),length=len(raw),zero_arithmetic_byte_equal=zero.tobytes()==raw,changed=int(np.count_nonzero(z!=w)),sha256=hashlib.sha256(payload).hexdigest()))
  copy(F.stat().st_size-i.tell())
 assert source.hexdigest()==ck['anchor_sha256'] and sha(patch)==digest.hexdigest() and patch.stat().st_size==F.stat().st_size
 ot={t.name:t for t in gguf.GGUFReader(patch).tensors};assert set(ot)==set(ts)
 changed={q['name']:q for q in stats};untouched=0
 for k,t in ot.items():
  assert (t.tensor_type,t.data.shape,t.data_offset,t.n_bytes)==(ts[k].tensor_type,ts[k].data.shape,ts[k].data_offset,ts[k].n_bytes)
  h=hashlib.sha256(t.data.tobytes()).hexdigest()
  if k in changed:assert h==changed[k]['sha256']
  else:assert h==hashlib.sha256(ts[k].data.tobytes()).hexdigest();untouched+=1
 assert untouched==430 and sum(q['changed'] for q in stats)>0
 result=dict(status='ACTUAL_I54_MATCHED_ARM_EXPORT',arm=arm,training_result_sha256=sha(O/'result.json'),anchor_sha256=ck['anchor_sha256'],checkpoint_sha256=rec['checkpoint_sha256'],output_sha256=digest.hexdigest(),output_bytes=patch.stat().st_size,targets=336,untouched=430,changed_elements=sum(q['changed'] for q in stats),stats=stats,limits='Exact Fusion F16 adapter targets; non-target bytes copied. NF4 bridge differs from MP deployment. Actual free generation next.')
 save(O/'export-result.json',result);print('RESULT',sha(O/'export-result.json'),json.dumps({k:v for k,v in result.items() if k!='stats'}),flush=True)
if __name__=='__main__':main()
