"""D03 paired physical export. Exact source bytes, verified matched optimizer
terminal, signed-zero preservation, independent all-tensor readback."""
import collections as C,hashlib,json,math,pathlib as P,sys,importlib.util,shutil
import numpy as np
import r33_evidence_import as base
R=base.R;D=base.D;O=R/'r33-evidence-v1/d03-fact-distill-v1';F=D/'anchor-fusion-v1/k64-q4mp.gguf'
def digest(x):return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast('B')).hexdigest()
def preserve(w,z,delta):
 assert w.dtype==z.dtype==np.float16 and w.shape==z.shape==delta.shape and np.isfinite(z).all() and np.isfinite(delta).all()
 a=np.array(z,copy=True);zero=delta==0
 a.view(np.uint16)[zero]=w.view(np.uint16)[zero]
 assert np.array_equal(a.view(np.uint16)[zero],w.view(np.uint16)[zero])
 return a
def validate_steps(plan,steps):
 assert len(steps)==plan['steps']==len(plan['schedule'])==7
 by={x['id']:x for x in plan['rows']};seen=[]
 for s,t in zip(plan['schedule'],steps):
  assert s['step']==t['step'] and s['ids']==[x['id'] for x in t['rows']] and s['weights']==[x['weight'] for x in t['rows']]
  assert math.isfinite(t['grad_norm']) and t['grad_norm']>0
  for a in t['rows']:
   q=by[a['id']];assert a['direction']==q['direction'] and a['role']==q['role'] and a['target_tokens']==len(q['input_ids'])-q['response_start'] and a['fact_tokens']==len(q['fact_positions'])
   assert math.isfinite(a['loss']) and math.isfinite(a['ce'])
   assert all(v is None or math.isfinite(v) for v in (a['fact_ce'],a['kl']))
   seen.append(a['id'])
 assert len(seen)==len(set(seen))==len(by)==26 and set(seen)==set(by)
def main(pin):
 import torch
 torch.set_num_threads(2);assert not torch.cuda.is_available()
 t=base.js(O/'training-complete.json',pin);assert t['status']=='ACTUAL_D03_MATCHED_TRAINING_COMPLETE'
 plan=base.js(O/'training-plan.json',t['plan_sha256']);rt=base.js(O/'runtime-preflight.json',t['preflight_sha256'])
 assert plan['anchor_sha256']==rt['anchor_sha256']==base.PINS['fusion'] and base.sha(F)==base.PINS['fusion']
 assert rt['plan_sha256']==t['plan_sha256'] and len(rt['frozen_hashes'])==766 and len(rt['initial_hashes'])==672
 assert base.sha(O/'anchor-top32.pt')==rt['anchor_cache_sha256'] and shutil.disk_usage(O).free>=35*2**30
 mp=R/'r30-k64-distill-v2/merge-v3.py';assert base.sha(mp)=='61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77'
 spec=importlib.util.spec_from_file_location('mapping',mp);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 mapping=m.pairs();reader=gguf.GGUFReader(F);ts={x.name:x for x in reader.tensors}
 assert len(mapping)==336 and len(ts)==766 and set(rt['initial_hashes'])=={q['key']+v for q in mapping for v in ('.A','.B')}
 results={}
 for arm in ('ce','fact'):
  out=O/arm;r=base.js(out/'result.json',t['arms'][arm]);assert r['status']=='ACTUAL_D03_ARM_OPTIMIZER_TERMINAL' and r['arm']==arm and r['plan_sha256']==t['plan_sha256'] and r['preflight_sha256']==t['preflight_sha256']
  assert r['initial_hashes']==rt['initial_hashes'] and r['frozen_hashes']==rt['frozen_hashes']
  assert base.sha(out/'steps.jsonl')==r['steps_sha256'];validate_steps(plan,base.jl(out/'steps.jsonl'))
  ck=out/'checkpoint.pt';assert base.sha(ck)==r['checkpoint_sha256'];a=torch.load(ck,map_location='cpu',weights_only=True)
  assert a['schema']=='r33-stored-fusion-fact-distill-v1' and a['arm']==arm and a['step']==7 and a['plan_sha256']==t['plan_sha256'] and a['anchor_sha256']==plan['anchor_sha256'] and a['mask_sha256']==plan['mask_sha256']
  ad=a['adapters'];assert set(ad)==set(rt['initial_hashes']) and sum(x.numel() for x in ad.values())==10076160
  assert all(x.dtype==torch.float32 and torch.isfinite(x).all() for x in ad.values())
  assert sum(digest(x.numpy())!=rt['initial_hashes'][n] for n,x in ad.items())==r['changed_adapter_tensors']>0
  op=a['optimizer'];assert len(op['state'])==672 and op['param_groups'][0]['lr']==plan['lr'] and all(float(x['step'])==7 and torch.isfinite(x['exp_avg']).all() and torch.isfinite(x['exp_avg_sq']).all() for x in op['state'].values())
  dest=out/'k64-q4mp.gguf';h=hashlib.sha256();source=hashlib.sha256();stats=[]
  with F.open('rb') as i,dest.open('xb') as o:
   def cp(n):
    assert n>=0
    while n:
     b=i.read(min(n,8<<20));assert b;source.update(b);h.update(b);o.write(b);n-=len(b)
   for q in sorted(mapping,key=lambda x:ts[x['gg']].data_offset):
    t0=ts[q['gg']];w=np.array(t0.data,copy=True);raw=w.tobytes()
    assert t0.tensor_type==gguf.GGMLQuantizationType.F16 and w.dtype==np.float16 and digest(w)==rt['frozen_hashes'][q['key']+'.weight']
    A,B=ad[q['key']+'.A'],ad[q['key']+'.B'];assert tuple(w.shape)==(B.shape[0],A.shape[1]) and A.shape[0]==B.shape[1]==8
    delta=(B@A)*2.;z=preserve(w,(torch.from_numpy(w).float()+delta).to(torch.float16).numpy(),delta.numpy());b=z.tobytes()
    cp(int(t0.data_offset)-i.tell());old=i.read(len(raw));assert old==raw;source.update(old);h.update(b);o.write(b)
    stats.append(dict(name=q['gg'],sha256=digest(z),changed=int(np.count_nonzero(z!=w))))
   cp(F.stat().st_size-i.tell())
  assert source.hexdigest()==plan['anchor_sha256'] and base.sha(dest)==h.hexdigest() and dest.stat().st_size==F.stat().st_size==11294002976
  ot={x.name:x for x in gguf.GGUFReader(dest).tensors};assert set(ot)==set(ts);patched={s['name']:s for s in stats}
  for n,v in ot.items():
   w=ts[n];assert (v.tensor_type,v.data.shape,v.data_offset,v.n_bytes)==(w.tensor_type,w.data.shape,w.data_offset,w.n_bytes)
   assert digest(v.data)==(patched[n]['sha256'] if n in patched else digest(w.data))
  assert sum(s['changed'] for s in stats)>0
  results[arm]=base.dump(out/'export-result.json',dict(status='ACTUAL_D03_PHYSICAL_EXPORT',arm=arm,training_complete_sha256=pin,model_sha256=h.hexdigest(),model_bytes=dest.stat().st_size,checkpoint_sha256=r['checkpoint_sha256'],patched_tensors=336,unchanged_tensors=430,changed_elements=sum(s['changed'] for s in stats),stats=stats,limits='Exact signed-zero-preserving F16 adapter overlay; all766 stored tensors verified; no quality claim.'))
  print('EXPORT',arm,results[arm],h.hexdigest(),flush=True)
 print('EXPORT_COMPLETE',base.dump(O/'export-complete.json',dict(status='ACTUAL_D03_PAIRED_PHYSICAL_EXPORT',training_complete_sha256=pin,arms=results)),flush=True)
if __name__=='__main__':assert len(sys.argv)==2;main(sys.argv[1])
