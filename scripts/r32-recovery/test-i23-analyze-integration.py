"""I23 exact-module synthetic analyze integration test; no model evidence."""
import importlib.util, json, tempfile, struct, math
from pathlib import Path
import numpy as np
source=Path(__file__).with_name('i23-decision-path.py')
spec=importlib.util.spec_from_file_location('i23',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert m.sha(source)=="97d5db94b748299f8a32252d1492c60244a14677613466e84c6dbd277b351963"
V=120832; EOS=120025
checks=[]
def capture(f,q,width,first,tail,mutate=False):
 n=len(q['prompt']);k=len(q['forced']);pos=0
 with f.open('wb') as out:
  out.write(struct.pack('<6i',0x52333231,V,n,n+k,width,0))
  while pos<n+k:
   c=min(32,n-pos) if pos<n else 1;out.write(struct.pack('<3i',pos,c,0));pos+=c
   x=np.zeros(V,dtype='<f4')
   if pos==n:
    x[17],x[18]=first
    if mutate:x[42]=.25
   elif n<pos<n+k: x[q['forced'][pos-n]]=tail
   out.write(x.tobytes())
  out.write(struct.pack('<i',-1))
with tempfile.TemporaryDirectory() as td:
 m.O=Path(td);rows=[]
 for i in range(16):
  d='zh-my' if i<8 else 'my-zh';role='recovery' if i%8<6 else 'protection'
  prompt=[1]*[1,32,33,65][i%4];prompt[-1]=100+i
  for label,first in [('reference',17),('contrast',18)]:rows.append(dict(id=str(i),direction=d,role=role,kind='synthetic',label=label,prompt=prompt,forced=[first,EOS]))
 inp=m.O/'inputs.txt';inp.write_text('synthetic fixture\n');plan={'rows':rows,'inputs_sha256':m.sha(inp),'limits':'synthetic only'};(m.O/'plan.json').write_text(json.dumps(plan))
 for arm,(_,width) in m.MODELS.items():
  (m.O/arm).mkdir()
  for j,q in enumerate(rows):
   first=(3.,1.) if arm=='teacher' else (1.,3.)
   tail=(5. if q['label']=='reference' else 0.) if arm=='fusion' else 2.
   capture(m.O/arm/f'{j}-0.bin',q,width,first,tail)
 m.analyze();r=json.loads((m.O/'result.json').read_text());assert len(r['rows'])==16 and len(r['files'])==64
 for row in r['rows']:
  t,f=row['arms']['teacher']['delta'],row['arms']['fusion']['delta']
  assert abs(t['first']-2.)<1e-12 and abs(t['sequence']-2.)<1e-12 and abs(f['first']+2.)<1e-12 and f['sequence']>0
  assert abs(f['suffix'])<1e-12 and abs(f['sequence']-f['first']-f['eos'])<1e-12
  assert abs(f['sequence']-(3+math.log(V)-math.log(V-1+math.exp(5))))<1e-12
 assert all(x['teacher']['first_positive']==x['teacher']['n'] and x['fusion']['first_positive']==0 and x['fusion']['sequence_positive']==x['fusion']['n'] for x in r['summary'].values())
 checks+=['64 actual synthetic file hashes/16 paired rows','analytic first/sequence/EOS deltas all 32 model pairs','direction/role aggregation','first/sequence disagreement counted']
 (m.O/'result.json').unlink()
 capture(m.O/'fusion/1-0.bin',rows[1],64,(1.,3.),0.,mutate=True)
 try:m.analyze()
 except AssertionError as e:assert 'paired causal prefix logits mismatch' in str(e);checks.append('actual analyze rejects same tokens with different prefix logits')
 else:raise RuntimeError('guard not enforced')
 assert not (m.O/'result.json').exists()
 capture(m.O/'fusion/1-0.bin',rows[1],64,(1.,3.),0.)
 plan['rows'][1]['prompt']=list(plan['rows'][1]['prompt']);plan['rows'][1]['prompt'][-1]+=1;(m.O/'plan.json').write_text(json.dumps(plan))
 try:m.analyze()
 except AssertionError:checks.append('actual analyze rejects different prompt tokens')
 else:raise RuntimeError('prompt guard not enforced')
 assert not (m.O/'result.json').exists()
 print(json.dumps({'status':'SYNTHETIC_ANALYZE_ONLY','exact_source_sha256':m.sha(source),'checks':checks,'checks_passed':len(checks),'synthetic_files':64,'synthetic_source_pairs':16},ensure_ascii=False))
