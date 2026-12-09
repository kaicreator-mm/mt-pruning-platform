"""Full-vocabulary numerical gates, applied to actual arrays, not summaries."""
import json, pathlib as P, hashlib,sys
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 x=np.fromfile(p,dtype='<f4')
 assert x.shape==(120832,) and np.isfinite(x).all(),str(p)
 return x.astype(np.float64)
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12))
def expected(panel,trained=False):
 files={f'{i}-{s}-{j}.f32' for i,r in enumerate(panel['rows']) for s in ('chunk','token','reset') for j in r['positions']}
 files|={f'{i}-rewind-{j}.f32' for i,r in enumerate(panel['rows']) for j in r['rewind_positions']}
 assert len(files)==325
 if trained:files.add('4-context-2047.f32')
 return files
def audit(panel,arm,original,zero=False):
 def arr(root,i,s,j):return read(root/f'{i}-{s}-{j}.f32')
 rows=[];cache=True;finite=True
 for i,r in enumerate(panel['rows']):
  for j in r['positions']:
   bc,bt=arr(original,i,'chunk',j),arr(original,i,'token',j)
   ec,et=arr(arm,i,'chunk',j),arr(arm,i,'token',j)
   cache &= bool(np.array_equal(ec,arr(arm,i,'reset',j)))
   if j in r['rewind_positions']:cache &= bool(np.array_equal(et,arr(arm,i,'rewind',j)))
   ac,at=rel(bc,ec),rel(bt,et)
   dd=float(np.linalg.norm((ec-et)-(bc-bt))/max(np.linalg.norm(bc),np.linalg.norm(bt),1e-12))
   arg=bool(bc.argmax()==ec.argmax() and bt.argmax()==et.argmax())
   ok=ac<=.002 and at<=.002 and dd<=.002 and arg
   if min(np.linalg.norm(bc),np.linalg.norm(bt))<1e-12:ok &= bool(np.array_equal(bc,ec) and np.array_equal(bt,et))
   rows.append({'row':i,'position':j,'direction':r['direction'],'A_chunk':ac,'A_token':at,'D':dd,'argmax_equal':arg,'original_absolute_diagnostic':rel(bc,bt),'extension_absolute_diagnostic':rel(ec,et),'zero_gate_pass':bool(ok)})
 failures=[{'row':r['row'],'position':r['position']} for r in rows if not r['zero_gate_pass']]
 return {'positions':len(rows),'cache_exact':bool(cache),'zero_gate_required':zero,'zero_gate_pass':not failures if zero else None,'zero_failed_positions':failures if zero else [],'original_absolute_gt_0_02':sum(r['original_absolute_diagnostic']>.02 for r in rows),'rows':rows,'pass':bool(cache and (not failures or not zero))}
if __name__=='__main__':
 p,orig,arm,out=map(P.Path,sys.argv[1:5]);panel=json.loads(p.read_text());out.write_text(json.dumps(audit(panel,arm,orig,True),indent=2)+'\n')
