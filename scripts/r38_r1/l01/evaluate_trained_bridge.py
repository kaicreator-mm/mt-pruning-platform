"""Reference from actual deployment-rounded weights and captured native tensors.
Runs on source host; only hashes/metrics are eligible for GitHub."""
import json,pathlib as P,sys,hashlib,collections
import numpy as np
import torch
import torch.nn.functional as F
from run_trained_bridge import sha,pin,write
R=P.Path.home()/'.cache/mt-pruning'
def ref_inputs(panel):
 q=list(map(int,(panel/'inputs.txt').read_text().split()));it=iter(q);nr=next(it);assert nr==4
 rows=[]
 for i in range(nr):
  assert next(it)==i;n=next(it);np_=next(it);pos=[next(it) for _ in range(np_)];ids=[next(it) for _ in range(n)];rows.append((pos,ids))
 assert next(it,None) is None
 return rows
def engram_ref(assets):
 from engram_index import keys,partitioned_index
 it=iter((assets/'support.txt').read_text().split())
 alias={int(next(it)):bytes.fromhex(next(it)).decode() for _ in range(int(next(it)))}
 support=set()
 for _ in range(int(next(it))):
  n=int(next(it));support.add(tuple(bytes.fromhex(next(it)).decode() for _ in range(n)))
 assert next(it,None) is None
 table=np.fromfile(assets/'table.f16',dtype='<f2').reshape(81920,32).astype(np.float32)
 w=torch.from_numpy(np.fromfile(assets/'projection.f32',dtype='<f4'));assert w.numel()==542721
 wk=w[:16384].reshape(128,128);wv=w[16384:278528].reshape(2048,128);wq=w[278528:540672].reshape(128,2048);g=w[540672:542720];b=w[-1]
 def indices(ids):
  out=[-1]*4
  for n,k in keys(ids,alias).items():
   if k in support:
    for h in range(2):out[(n-2)*2+h]=partitioned_index(k,n,h,{2:8192,3:32768})
  return out
 def gathered(ix):
  z=np.zeros((4,32),np.float32)
  for i,j in enumerate(ix):
   if j>=0:z[i]=table[j]
  return z.reshape(128)
 def residual(h,z):
  hn=h*torch.rsqrt(h.square().mean()+1e-5)
  q=F.normalize(F.linear(hn,wq),dim=0,eps=1e-6);k=F.normalize(F.linear(z,wk),dim=0,eps=1e-6)
  conf=torch.sigmoid(4*(q*k).sum());gate=.5*torch.tanh(hn@g+b)
  return F.linear(z,wv)*(gate*conf)
 return indices,gathered,residual
def run(S,O,k):
 torch.set_num_threads(1)
 r=json.loads((O/'result.json').read_text());p=json.loads((O/'plan.json').read_text());pin(O/'plan.json',r['plan_sha256'])
 assert r['status']=='ACTUAL_BRIDGE_OBSERVATIONS_CAPTURED' and set(r['arms'])==set(p['arms'])
 panel=R/'r38-r1-n02-v1/prospective-panel';pin(panel/'plan.json',p['panel_sha256']);pin(panel/'inputs.txt',p['input_sha256'])
 rows=ref_inputs(panel)
 prior=S/'prospective-native-v1';pin(prior/'result.json',p['prior_result_sha256'])
 trained=S/'trained-v2-final' if k=='n02' else R/'r38-r1-l01-packed-v1/trained-v2'
 pin(trained/'manifest.json',p['trained_manifest_sha256'])
 m=json.loads((trained/'manifest.json').read_text())
 for n,a in m['assets'].items():pin(trained/n,a['sha256'])
 out={'status':'ACTUAL_LOCAL_RESIDUAL_DIAGNOSTIC','observer_parity_all':r['observer_parity_all'],'capture_result_sha256':sha(O/'result.json'),'arms':{},'technical_qualification':'HOLD_UNCHANGED'}
 for a,ar in r['arms'].items():
  d=O/a/'bridge'
  assert ar['trace_hashes']=={f.name:sha(f) for f in d.glob('*.f32')}
  pin(O/(a+'.log'),ar['log_sha256'])
  rec=[];index_count=0;index_ok=True;gather_ok=True;actual={}
  if k=='n02':
   assets=trained if a=='trained' else prior/(a+'-assets')
   ixref,zref,resref=engram_ref(assets)
   gfile=O/(a+'-gather.f32');pin(gfile,ar['gather_sha256'])
   gathers=np.fromfile(gfile,dtype='<f4').reshape(-1,128);pending=[];batch=None
   for ln in (O/(a+'.log')).read_text().splitlines():
    if ln.startswith('R38_BRIDGE_BATCH '):
     assert not pending
     _,i,s,start,n=ln.split();batch=(int(i),s,int(start),int(n));pending=list(range(batch[2],batch[2]+batch[3]))
    elif ln.startswith('R38_BRIDGE_INDEX '):
     _,pos,*ix=ln.split();pos=int(pos);ix=list(map(int,ix));assert len(ix)==4 and pending and pending.pop(0)==pos
     i,s,_,_=batch;ids=rows[i][1] if i<4 else (rows[0][1]*((2048//len(rows[0][1]))+1))[:2048]
     exp=ixref(ids[max(0,pos-2):pos+1]);index_ok &= ix==exp
     z=gathers[index_count];gather_ok &= bool(np.array_equal(z,zref(exp)))
     if i<4 and s in ('chunk','token') and pos in rows[i][0]:
      key=(i,s,pos);assert key not in actual;actual[key]=(ix,z.copy())
     index_count+=1
   assert not pending and index_count==len(gathers) and len(actual)==206
  else:
   w=trained/'loop.f32' if a=='trained' else prior/'zero.f32'
   v=torch.from_numpy(np.fromfile(w,dtype='<f4'));assert v.numel()==18433
   A=v[:8192].reshape(4,2048);B=v[8192:16384].reshape(2048,4);g=v[16384:18432];b=v[-1]
  def read(i,s,j,n,occ=0):
   f=d/f'{i}-{s}-{j}-{n}-{occ}.f32';x=np.fromfile(f,dtype='<f4')
   assert x.shape==(2048,) and np.isfinite(x).all()
   return torch.from_numpy(x)
  for i,(positions,ids) in enumerate(rows):
   for s in ('chunk','token'):
    for j in positions:
     h=read(i,s,j,'l_out-14')
     if k=='n02':
      ix,z=actual[i,s,j];ref=resref(h,torch.from_numpy(z));got=read(i,s,j,'r38_engram_delta');end=read(i,s,j,'r38_engram_out-15');base=h;unsupported=all(x<0 for x in ix)
      transition=None
     else:
      u=read(i,s,j,'l_out-18',0);v=read(i,s,j,'l_out-18',1);reentry=read(i,s,j,'block_loop_reentry-48')
      norm=u*torch.rsqrt(u.square().mean()+1e-5)
      delta=F.linear(F.linear(norm,A),B);delta=delta*torch.minimum(torch.ones(()),.1*torch.linalg.vector_norm(h)/torch.linalg.vector_norm(delta).clamp_min(1e-12))
      ref_transition=h+.125*(u-h)+delta
      transition=float(torch.linalg.vector_norm(ref_transition-reentry)/max(float(torch.linalg.vector_norm(ref_transition)),1e-12))
      ref=.5*torch.tanh(norm@g+b)*(v-u);got=read(i,s,j,'r38_loop_delta');end=read(i,s,j,'block_loop_exit-51');base=u;unsupported=False
     hn=float(torch.linalg.vector_norm(base));rn=float(torch.linalg.vector_norm(ref));gn=float(torch.linalg.vector_norm(got))
     rel=float(torch.linalg.vector_norm(ref-got))/max(rn,1e-6*hn,1e-12)
     zero_required=(a=='zero' or a=='reject' or unsupported)
     rec.append({'row':i,'position':j,'schedule':s,'direction':p['positions'][i]['direction'],'residual_rel_l2':rel,'native_active_ratio':gn/max(hn,1e-12),'reference_active_ratio':rn/max(hn,1e-12),'zero_required':zero_required,'zero_exact':bool(torch.count_nonzero(got)==0 and torch.equal(end,base)) if zero_required else None,'transition_rel_l2':transition,'pass':rel<=.005 and (not zero_required or (torch.count_nonzero(got)==0 and torch.equal(end,base))) and (transition is None or transition<=.005)})
  for x in rec:x['pass']=bool(x['pass'])
  active={s:max((x['native_active_ratio'] for x in rec if x['direction']==s),default=0) for s in ('my-zh','zh-my')}
  out['arms'][a]={'rows':rec,'count':len(rec),'index_count':index_count,'actual_access_indices_and_mask_exact':index_ok if k=='n02' else None,'gather_exact':gather_ok if k=='n02' else None,'max_residual_rel_l2':max(x['residual_rel_l2'] for x in rec),'failed':sum(not x['pass'] for x in rec),'active_ratio_by_direction':active,'active_both_directions':all(x>1e-6 for x in active.values()),'observer_exact':ar['observer_exact'],'limits':'Masked native indices are -1 because no table access occurs; compare actual used indices and masks, not hypothetical rejected indices.' if k=='n02' else 'Actual native before-add residual; transition additionally compared to deployment-rounded reference.'}
  print(a,out['arms'][a]['max_residual_rel_l2'],out['arms'][a]['failed'],active,index_count,index_ok,gather_ok,flush=True)
 out['local_bridge_pass']=bool(out['observer_parity_all'] and all(x['failed']==0 and x['actual_access_indices_and_mask_exact'] is not False and x['gather_exact'] is not False for x in out['arms'].values()) and out['arms']['trained']['active_both_directions'])
 write(O/'bridge-evaluation.json',out)
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]),sys.argv[3])
