"""Posthoc diagnosis only. Frozen absolute cache gate stays unchanged."""
import hashlib,json,pathlib as P,sys
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(O):
 x=json.loads((O/'result.json').read_text())
 assert x['status']=='ACTUAL_NATIVE_TECHNICAL_WITNESS_NEGATIVE' and not x['gates']['cache']
 assert sha(O/'plan.json')==x['plan_sha256']
 out={}
 for arm,r in x['runs'].items():
  assert sha(O/(arm+'.log'))==r['log_sha256']
  out[arm]={}
  for f,h in r['logits_hashes'].items():
   p=O/arm/f;assert sha(p)==h
   a=np.fromfile(p,dtype='<f4');assert a.shape==(120832,) and np.isfinite(a).all();out[arm][f]=a
 def cmp(a,b):
  return {'relative_l2':float(np.linalg.norm(a.astype(np.float64)-b.astype(np.float64))/max(np.linalg.norm(a.astype(np.float64)),1e-30)),'argmax_equal':bool(a.argmax()==b.argmax()),'bit_exact':bool(a.tobytes()==b.tobytes())}
 rows=[]
 for i in range(2):
  for mode in ('chunk','token','rewind','reset'):
   f=f'{i}-{mode}.f32'
   rows.append({'row':i,'schedule':mode,'original_off':cmp(out['original'][f],out['off'][f]),'off_zero':cmp(out['off'][f],out['zero'][f]),'off_nonzero':cmp(out['off'][f],out['nonzero'][f])})
 assert all(r['original_off']['bit_exact'] for r in rows)
 return {'status':'ACTUAL_MATCHED_SHAPE_DIAGNOSTIC_ABSOLUTE_CACHE_GATE_STILL_FAIL','raw_logit_hashes_verified':sum(len(r) for r in out.values()),'log_hashes_verified':len(out),'original_off_all_schedules_bit_exact':True,'rows':rows,'original_cache_gap':[r['chunk_token']['relative_l2'] for r in x['cache']['original']],'zero_cache_gap':[r['chunk_token']['relative_l2'] for r in x['cache']['zero']],'nonzero_cache_gap':[r['chunk_token']['relative_l2'] for r in x['cache']['nonzero']],'absolute_gate_unchanged':False,'limits':'Posthoc same schedule comparison isolates added difference but not a new acceptance gate or proof of cross-shape parity. No rerun, no new generation.'}
if __name__=='__main__':print(json.dumps(run(P.Path(sys.argv[1])),indent=2,sort_keys=True))
