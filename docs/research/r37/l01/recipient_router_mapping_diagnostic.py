"""R37 L01 one fixed 15->16 bank, preserve recipient router and weights.
Actual historical source-only prefill diagnostic; no model training, no runtime tie."""
import collections as C,hashlib as H,json,pathlib as P,struct,sys,time,resource
import numpy as np
from scipy.optimize import linear_sum_assignment
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';A=D/'ngram-fusion-structure-v1';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=R/'r37-l01-recipient-map-v1'
def sha(p):
 h=H.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p,h):
 assert sha(p)==h,str(p);return json.loads(p.read_bytes())
def prefill(p,q):
 b=p.read_bytes();n=len(q['prompt_ids']);magic,nv,prompt,total,w,on=struct.unpack_from('<6i',b)
 assert (magic,nv,prompt,w,on)==(0x52333231,120832,n,64,1)
 off=24;pos=0;want={f'{k}-16' for k in ('ffn_norm','ffn_moe_out','ffn_moe_topk','ffn_moe_weights_scaled')}
 while pos<n:
  a,k,nt=struct.unpack_from('<3i',b,off);off+=12;assert a==pos and k==min(32,n-pos) and nt==378
  pos+=k;off+=nv*4;z={}
  for _ in range(nt):
   ln,=struct.unpack_from('<i',b,off);off+=4;tag=b[off:off+ln].decode('ascii');off+=ln;cnt,=struct.unpack_from('<i',b,off);off+=4
   if pos==n and tag in want:z[tag]=np.frombuffer(b,dtype='<f4',count=cnt,offset=off).copy()
   off+=cnt*4
  if pos==n:
   assert set(z)==want and all(np.isfinite(v).all() for v in z.values());return z
 raise AssertionError('no prefill')
def main():
 start=time.monotonic()
 lease=json.loads((P.Path.home()/'.cache/v100-shared-lease/lease.json').read_text())
 assert lease['kind']=='cpu' and lease['batch']=='r37-l01-recipient-map-v1' and lease['project']=='mt-pruning-platform'
 assert '/r37-l01-recipient-map-v1.service' in P.Path('/proc/self/cgroup').read_text()
 m=read(F/'dataset-manifest.json','b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d')
 rights=read(R/'r31-scale-training-v1/owner-rights-wave01.json',m['rights_sha256']);assert rights['permissions']['source']['allowed']
 lp=F/'train-lineage.jsonl';assert sha(lp)==m['files'][lp.name]['sha256'];line={}
 for s in lp.open():
  a=json.loads(s);line[a['id']]={k:a[k] for k in ('article','direction','source_sha256','response_start')}
  line[a['id']]['prompt_hash']=H.sha256(np.asarray(a['input_ids'][:a['response_start']],dtype='<i4').tobytes()).hexdigest()
 old=read(R/'r35-wave01-functional-v1/result.json','ea03ac0a46628ecb32a5003c6868aed08a58d095c7c643f6be91640a103a64fd')
 assert old['fit_only_pair_for_bounded_adapter']=='15->16'
 selected={x['id'] for x in old['source_roles'] if x['split']=='fit' and x['phase']=='prefill'}
 assert len(selected)==32
 plan=read(A/'plan.json','f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87');cap=read(A/'capture-complete.json','ea20bd1502fe6ebbd9e0e4b0592f189eb4b3afd6ef2d56055e7cef34acf5b6b2')
 fitids=set()
 for dr in ('zh-my','my-zh'):
  group=sorted([q['id'] for q in plan['rows'] if q['id'] in selected and q['direction']==dr],key=lambda s:H.sha256(('r37-l01-fixed-fit-v1:'+s).encode()).hexdigest())
  assert len(group)==16;fitids.update(group[:8])
 X=[];Y=[];I=[];W=[];meta=[];rawhash={}
 for i,q in enumerate(plan['rows']):
  if q['id'] not in selected:continue
  a=line[q['id']];assert q['split']=='fit' and q['direction']==a['direction'] and q['group']==a['article'] and q['source_sha256']==a['source_sha256']
  assert a['response_start']==len(q['prompt_ids']) and a['prompt_hash']==H.sha256(np.asarray(q['prompt_ids'],dtype='<i4').tobytes()).hexdigest()
  f=A/'fusion'/f'{i}-1.bin';key=str(f.relative_to(D));h=cap['files'][key]['sha256'];assert h==old['capture_hashes'][key] and sha(f)==h
  z=prefill(f,q);rawhash[key]=h;X.append(z['ffn_norm-16']);Y.append(z['ffn_moe_out-16']);I.append(z['ffn_moe_topk-16'].astype(int));W.append(z['ffn_moe_weights_scaled-16'])
  meta.append({'id':q['id'],'direction':q['direction'],'source_sha256':q['source_sha256'],'role':'archival_fit' if q['id'] in fitids else 'archival_diagnostic'})
 X=np.stack(X).astype(np.float32);Y=np.stack(Y).astype(np.float32);I=np.stack(I);W=np.stack(W)
 assert X.shape==Y.shape==(32,2048) and I.shape==W.shape==(32,8)
 fit=np.array([q['role']=='archival_fit' for q in meta]);assert fit.sum()==16
 model=D/'anchor-fusion-v1/k64-q4mp.gguf';modelsha='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170';assert sha(model)==modelsha
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 ts={t.name:t for t in gguf.GGUFReader(model).tensors};assert len(ts)==766
 mask=read(R/'r28-mask-design/out/mask-robust64.json','b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3');mask=mask.get('kept') or mask;assert all(len(set(mask[str(l)]))==64 for l in (15,16))
 used={}
 def raw(l,n,e=None):
  t=ts[f'blk.{l}.{n}'];v=t.data if e is None else t.data[e];used[f'{l}/{n}/{e}']=H.sha256(v.tobytes()).hexdigest();a=gguf.quants.dequantize(v,t.tensor_type).astype(np.float32,copy=False);assert np.isfinite(a).all();return a
 w=raw(16,'ffn_gate_inp.weight');b=raw(16,'exp_probs_b');p=1/(1+np.exp(-np.clip(X@w.T,-80,80)));ids=np.argsort(-(p+b),axis=1,kind='stable')[:,:8];v=np.take_along_axis(p,ids,axis=1);v=v/v.sum(1,keepdims=True)*2.826
 assert all(set(a)==set(b) for a,b in zip(ids,I))
 max_weight=max(abs(float(v[i,j])-float(W[i,list(I[i]).index(e)])) for i in range(32) for j,e in enumerate(ids[i]));assert max_weight<=.005
 # Same h (recipient L16); donor router is never used. Target router selects logical slots.
 def expert(l,e):
  g,u,d=[raw(l,'ffn_'+s+'_exps.weight',e) for s in ('gate','up','down')];assert g.shape==u.shape==(768,2048) and d.shape==(2048,768)
  G=X@g.T;U=X@u.T;return ((G/(1+np.exp(-np.clip(G,-80,80))))*U)@d.T
 target_slots=sorted(set(I.ravel()));fit_slots=sorted(set(I[fit].ravel()));diag_slots=sorted(set(I[~fit].ravel()))
 tv={int(e):expert(16,int(e)) for e in target_slots}
 donor=np.stack([expert(15,e) for e in range(64)]) # 64*32*2048 FP32
 ref=np.zeros_like(X,dtype=np.float64)
 for i in range(32):
  ref[i]=sum(float(w)*tv[int(e)][i] for e,w in zip(I[i],W[i]))
 norm=lambda x:np.linalg.norm(x,axis=1)
 native_bridge=norm(ref-Y)/np.maximum(norm(Y),1e-30);assert native_bridge.max()<=.15
 # Fit-only assignment of observed recipient slots to donor slots; direction-balanced groups,
 # weighted by recipient routing weights; remaining slots deterministic but UNOBSERVED.
 cost=[]
 for t in fit_slots:
  ix=np.where(fit&(I==t).any(1))[0];assert len(ix)>0
  wt=(W[ix]*(I[ix]==t)).sum(1).astype(np.float64)
  dest=tv[int(t)][ix];den=np.maximum(np.sum(dest.astype(np.float64)**2,axis=1),1e-20)
  errs=np.sum((donor[:,ix,:].astype(np.float64)-dest[None,:,:])**2,axis=2)/den[None,:]
  cost.append(np.sum(errs*(wt**2)[None,:],axis=1)/np.sum(wt**2))
 rr,cc=linear_sum_assignment(np.stack(cost));assert len(rr)==len(fit_slots)
 mapping={int(fit_slots[i]):int(j) for i,j in zip(rr,cc)}
 # Unsupported logical slots never qualify: fill solely to make bijective diagnostic.
 for t in range(64):
  if t not in mapping and t not in mapping.values():mapping[t]=t
 left=[t for t in range(64) if t not in mapping];free=[s for s in range(64) if s not in mapping.values()];mapping.update(zip(left,free));assert set(mapping)==set(mapping.values())==set(range(64))
 arms={'zero':np.zeros_like(ref),'slot_identity':np.zeros_like(ref),'fit_mapped':np.zeros_like(ref)}
 for i in range(32):
  arms['slot_identity'][i]=sum(float(w)*donor[int(e),i] for e,w in zip(I[i],W[i]))
  arms['fit_mapped'][i]=sum(float(w)*donor[mapping[int(e)],i] for e,w in zip(I[i],W[i]))
 errors={k:norm(ref-x)/np.maximum(norm(ref),1e-30) for k,x in arms.items()}
 summary={}
 for dr in ('zh-my','my-zh'):
  for role in ('archival_fit','archival_diagnostic'):
   ix=[i for i,z in enumerate(meta) if z['direction']==dr and z['role']==role];assert len(ix)==8
   summary[dr+'/'+role]={k:float(np.mean(e[ix])) for k,e in errors.items()}
   summary[dr+'/'+role]['mapped_better_than_zero_sources']=int(np.sum(errors['fit_mapped'][ix]<errors['zero'][ix]))
   summary[dr+'/'+role]['mapped_better_than_identity_sources']=int(np.sum(errors['fit_mapped'][ix]<errors['slot_identity'][ix]))
   summary[dr+'/'+role]['unsupported_routed_calls']=int(sum(int(e) not in fit_slots for i in ix for e in I[i]))
 bank={}
 for l in (15,16):
  bank[str(l)]={s:{'type':str(ts[f'blk.{l}.ffn_{s}_exps.weight'].tensor_type.name),'shape':list(map(int,ts[f'blk.{l}.ffn_{s}_exps.weight'].shape)),'bytes':int(ts[f'blk.{l}.ffn_{s}_exps.weight'].data.nbytes)} for s in ('gate','up','down')}
  bank[str(l)]['total_unique_payload_bytes']=sum(x['bytes'] for x in bank[str(l)].values())
 out={'status':'ACTUAL_RECIPIENT_ROUTER_MAPPING_ARCHIVE_DIAGNOSTIC_NOT_ADMISSION','pair':[15,16],'model_sha256':modelsha,'source_rights_basis':'prior Owner source attestation only; source prompt states only, no target/forced labels; new lawful fit eligibility not proven','capture_hashes':rawhash,'weight_hashes':used,'source_roles':meta,'fit_observed_slots':len(fit_slots),'diagnostic_observed_slots':len(diag_slots),'unobserved_fit_slots':64-len(fit_slots),'diagnostic_unseen_slots':len(set(diag_slots)-set(fit_slots)),'mapping':[{'recipient_logical_original_id':mask['16'][i],'recipient_slot':i,'donor_original_id':mask['15'][mapping[i]],'donor_slot':mapping[i],'fit_supported':i in fit_slots} for i in range(64)],'summary':summary,'native_bridge_max':float(native_bridge.max()),'router_weight_delta_max':max_weight,'bank_layout':bank,'gross_recipient_bank_bytes_if_actually_removed':bank['16']['total_unique_payload_bytes'],'seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'limits':['Fixed pair from R35, recipient router vs prior donor-router direct, one diagnostic assignment, no parameter/gradient training or runtime tie.','Both partitions historical exposed source-only prefill, not independent fresh/eligibility; no decode support.','Full bijection includes unsupported slots, cannot qualify actual sharing; no net bytes saved until real unique storage removal/adapter accounting.','Same-state local proxy not downstream task or learned state effect, no new legal fit/translation/qualification.']}
 with (O/'result.json').open('x') as f:json.dump(out,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
 print('L01_ACTUAL',json.dumps({k:out[k] for k in ('fit_observed_slots','diagnostic_observed_slots','unobserved_fit_slots','diagnostic_unseen_slots','summary','native_bridge_max','gross_recipient_bank_bytes_if_actually_removed','seconds','peak_rss_kib')},ensure_ascii=False),sha(O/'result.json'),flush=True)
if __name__=='__main__':main()
