"""I65 compare actual matched terminal update geometry without materializing full deltas."""
import hashlib,json,pathlib as P,math,statistics as S,collections,sys
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for v in iter(lambda:f.read(8<<20),b''):h.update(v)
 return h.hexdigest()
def rd(p,h=None):
 if h is not None:assert sha(p)==h,p
 return json.loads(p.read_text())
def inner(a,b,c,d):
 # <BA,DC>_F = sum((B^T D) * (A C^T)); exact small-rank contraction.
 return float(((b.T@d)*(a@c.T)).sum())*4
def geom(a,b,c,d):
 n=inner(a,b,a,b);m=inner(c,d,c,d);cross=inner(a,b,c,d)
 assert n>0 and m>0 and math.isfinite(cross)
 diff=max(0,n+m-2*cross);cos=cross/math.sqrt(n*m)
 assert -1.000001<=cos<=1.000001
 return dict(nf4_norm2=n,stored_norm2=m,cross=cross,cosine=max(-1,min(1,cos)),relative_difference=math.sqrt(diff/n),norm_ratio=math.sqrt(m/n))
def aggregate(rows):
 n=sum(r['nf4_norm2'] for r in rows);m=sum(r['stored_norm2'] for r in rows);c=sum(r['cross'] for r in rows)
 return dict(count=len(rows),cosine=c/math.sqrt(n*m),relative_difference=math.sqrt(max(0,n+m-2*c)/n),norm_ratio=math.sqrt(m/n),median_module_cosine=S.median(r['cosine'] for r in rows),min_module_cosine=min(r['cosine'] for r in rows))
def main():
 import torch
 torch.set_num_threads(2);assert not torch.cuda.is_available()
 R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';A=D/'i59-primary-direct-v1';B=D/'i64-stored-direct-v1';O=D/'i65-matched-update-diagnostics-v1'
 ra=rd(A/'result.json','5d7e19882235ffcdda0c9a9ea4f4d4301f2fd64634ea06e5022065589ba20d56');rb=rd(B/'result.json','1464a6097371c2bce5fed54e0e71e7302dd3f34af8c3513027e73406957633b0')
 assert ra['initial_hashes']==rb['initial_hashes'] and ra['target_hashes']==rb['target_hashes'] and ra['route_hashes']==rb['route_hashes']
 p=rd(B/'paired-result.json','f694c16247fab5c61782eb0449e3793b041167b1799b92d01d496b8de1cdaa00');g=rd(B/'semantic-gate.json','27658a4910a4c5e79647fa95ab3d727f28b9c4e987c215eea0b90862a3a19b91');assert not g['admitted']
 for path,rec in [(A,ra),(B,rb)]:
  assert sha(path/'step-000018.pt')==rec['checkpoint_sha256'] and sha(path/'steps.jsonl')==rec['steps_sha256']
 ca=torch.load(A/'step-000018.pt',map_location='cpu',weights_only=True);cb=torch.load(B/'step-000018.pt',map_location='cpu',weights_only=True)
 assert ca['step']==cb['step']==18 and ca['anchor_sha256']==cb['anchor_sha256'] and ca['mask_sha256']==cb['mask_sha256']
 aa=ca['adapters'];bb=cb['adapters'];assert set(aa)==set(bb)==set(ra['initial_hashes']) and len(aa)==672
 rows=[]
 for key in sorted(k[:-2] for k in aa if k.endswith('.A')):
  a,b,c,d=(x.double() for x in (aa[key+'.A'],aa[key+'.B'],bb[key+'.A'],bb[key+'.B']))
  assert a.shape==c.shape and b.shape==d.shape and a.shape[0]==b.shape[1]==8
  row=geom(a,b,c,d);row.update(key=key,layer=int(key.split('.')[1]),module=key.split('.')[-1]);rows.append(row)
 assert len(rows)==336
 bymodule={m:aggregate([r for r in rows if r['module']==m]) for m in sorted({r['module'] for r in rows})}
 byband={f'{start}-{end}':aggregate([r for r in rows if start<=r['layer']<=end]) for start,end in [(0,14),(15,31),(32,47)]}
 terms=[]
 assert len(ra['terms'])==len(rb['terms'])==18
 for i,(s,t) in enumerate(zip(ra['terms'],rb['terms']),1):
  assert s['step']==t['step']==i and len(s['rows'])==len(t['rows'])==4
  for u,v in zip(s['rows'],t['rows']):
   assert all(u[k]==v[k] for k in ('id','direction','role','prompt_tokens','target_tokens','weight'))
   terms.append(dict(step=i,id=u['id'],direction=u['direction'],role=u['role'],target_tokens=u['target_tokens'],nf4_nll=u['nll'],stored_nll=v['nll'],delta=v['nll']-u['nll']))
 assert len(set(t['id'] for t in terms))==72
 losses={}
 for d in ('zh-my','my-zh'):
  for role in ('fit','replay'):
   t=[x for x in terms if x['direction']==d and x['role']==role]
   losses[d+'/'+role]=dict(rows=len(t),mean_nf4_nll=S.mean(x['nf4_nll'] for x in t),mean_stored_nll=S.mean(x['stored_nll'] for x in t),mean_delta=S.mean(x['delta'] for x in t),stored_lower=sum(x['delta']<0 for x in t))
 equality={}
 for d in ('zh-my','my-zh'):
  for role in ('held','retention'):
   t=[x for x in p['rows'] if x['direction']==d and x['role']==role]
   equality[d+'/'+role]=dict(rows=len(t),same_nf4=sum(x['primary_direct']==x['nf4_direct'] for x in t),same_anchor_nf4=sum(x['nf4_direct']==x['primary_fusion'] for x in t),same_anchor_stored=sum(x['primary_direct']==x['primary_fusion'] for x in t))
 result=dict(status='ACTUAL_I65_MATCHED_UPDATE_GEOMETRY',aggregate=aggregate(rows),by_module=bymodule,by_layer_band=byband,modules=rows,losses=losses,terms=terms,equality=equality,limits='Exact low-rank delta geometry, not weight-space causality or a new quality claim. Training NLL across bridges is descriptive; neither arm admitted.')
 O.mkdir(mode=0o700)
 with (O/'result.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
 print('RESULT',sha(O/'result.json'),json.dumps({k:v for k,v in result.items() if k not in ('modules','terms')},sort_keys=True),flush=True)
if __name__=='__main__':main()
