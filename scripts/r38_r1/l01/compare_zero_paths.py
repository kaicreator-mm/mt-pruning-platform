"""Read-only paired native vector integrity and diagnostic; no model execution."""
import hashlib,json,pathlib as P,sys,time
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(root,out):
 t=time.monotonic()
 paths={'loop':root/'r38-r1-l01-native-v1/prospective-native-v1','engram':root/'r38-r1-n02-v1/prospective-native-v1'}
 pins={'loop':'01ecf2267cc19994973ffc115084a73f0a72609c206c2a70f7d87c305d8bba96','engram':'759641db5534ff507f3fc9d62157cd4322a7d9ebcc8d3e313ffdfa270c8664b4'}
 rr={}; hashes={}; count=0
 for k,d in paths.items():
  assert sha(d/'result.json')==pins[k];r=json.loads((d/'result.json').read_text());rr[k]=r;hashes[k]={}
  assert sha(d/'plan.json')==r['plan_sha256']
  for a,v in r['arms'].items():
   fs={f.name:sha(f) for f in (d/a).glob('*.f32')}
   assert fs==v['logit_hashes'];hashes[k][a]=fs;count+=len(fs)
 def compare(a,b):
  assert set(a)==set(b)
  bad=sorted(k for k in a if a[k]!=b[k])
  return {'n':len(a),'exact':len(a)-len(bad),'different':bad}
 pairs={a:compare(hashes['loop'][a],hashes['engram'][a]) for a in ('original','off','zero')}
 pairs['engram_zero_reject']=compare(hashes['engram']['zero'],hashes['engram']['reject'])
 pairs['original_zero']=compare(hashes['loop']['original'],hashes['loop']['zero'])
 rows=[]
 for v in rr['loop']['rows']:
  i,j=v['row'],v['position'];name=f'{i}-token-{j}.f32'
  x=np.fromfile(paths['loop']/'original'/name,dtype='<f4').astype(np.float64)
  y=np.fromfile(paths['loop']/'zero'/name,dtype='<f4').astype(np.float64)
  assert x.size==y.size==120832 and np.isfinite(x).all() and np.isfinite(y).all()
  e=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12))
  assert abs(e-v['zero']['A_token'])<1e-12
  rows.append({'row':i,'position':j,'direction':v['direction'],'relative_l2':e,'different_logits':int(np.count_nonzero(x!=y)),'max_abs':float(np.max(np.abs(x-y))),'argmax_equal':bool(x.argmax()==y.argmax()),'gate_pass':v['zero']['pass']})
 result={'status':'ACTUAL_EXISTING_RAW_VECTOR_DIAGNOSTIC','source_result_sha256':pins,'verified_vector_files':count,'pairs':pairs,'rows':rows,'failed':[r for r in rows if not r['gate_pass']],'new_model_requests':0,'technical_qualification':'HOLD_UNCHANGED','wall_seconds':round(time.monotonic()-t,3)}
 out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='rows'},sort_keys=True))
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
