"""R37 D01 fixed L15 archived source-only prefill diagnostic.
Not training, no target use, no eligibility or free-generation claim.
Run source-host CPU under #27, never load a GPU backend."""
import collections as C, hashlib as H, json, pathlib as P, struct, sys, time, resource
import numpy as np
R=P.Path.home()/'.cache/mt-pruning'; D=R/'r32-capability-recovery-v2'; A=D/'ngram-fusion-structure-v1'; F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen'
O=R/'r37-d01-source-prefill-v1'; L=15
def sha(p):
 h=H.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p,pin):
 assert sha(p)==pin,str(p);return json.loads(p.read_bytes())
def parse_prefill(p,q):
 # Raw file hash checked separately. Stop at end of prompt; never inspect target tokens/logits.
 b=p.read_bytes();n=len(q['prompt_ids']);magic,nv,prompt,total,w,on=struct.unpack_from('<6i',b)
 assert (magic,nv,prompt,w,on)==(0x52333231,120832,n,64,1)
 off=24;pos=0
 want={f'{k}-{L}' for k in ('ffn_norm','ffn_moe_out','ffn_moe_topk','ffn_moe_weights_scaled')}
 while pos<n:
  a,k,nt=struct.unpack_from('<3i',b,off);off+=12
  assert a==pos and k==min(32,n-pos) and nt==378
  pos+=k;off+=nv*4;z={}
  for _ in range(nt):
   ln,=struct.unpack_from('<i',b,off);off+=4;tag=b[off:off+ln].decode('ascii');off+=ln;cnt,=struct.unpack_from('<i',b,off);off+=4
   if pos==n and tag in want:z[tag]=np.frombuffer(b,dtype='<f4',count=cnt,offset=off).copy()
   off+=cnt*4
  if pos==n:
   assert set(z)==want and all(np.isfinite(x).all() for x in z.values());return z
 raise AssertionError('no final prefill')
def main():
 start=time.monotonic()
 lease=json.loads((P.Path.home()/'.cache/v100-shared-lease/lease.json').read_text());assert lease['kind']=='cpu' and lease['project']=='mt-pruning-platform' and lease['batch']=='r37-d01-source-prefill-v1'
 assert '/r37-d01-source-prefill-v1.service' in P.Path('/proc/self/cgroup').read_text()
 m=read(F/'dataset-manifest.json','b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d')
 rights=read(R/'r31-scale-training-v1/owner-rights-wave01.json',m['rights_sha256']);assert rights['permissions']['source']['allowed']
 # Only metadata and source prompt boundaries. Do not use teacher text/response prefix.
 lp=F/'train-lineage.jsonl';assert sha(lp)==m['files'][lp.name]['sha256']
 line={}
 for s in lp.open():
  a=json.loads(s);line[a['id']]={k:a[k] for k in ('id','article','direction','source_sha256','response_start','teacher')}
  line[a['id']]['prompt_sha256']=H.sha256(np.asarray(a['input_ids'][:a['response_start']],dtype='<i4').tobytes()).hexdigest()
 assert len(line)==2000
 old=read(R/'r35-wave01-functional-v1/result.json','ea03ac0a46628ecb32a5003c6868aed08a58d095c7c643f6be91640a103a64fd')
 plan=read(A/'plan.json','f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87')
 cap=read(A/'capture-complete.json','ea20bd1502fe6ebbd9e0e4b0592f189eb4b3afd6ef2d56055e7cef34acf5b6b2')
 selected={a['id'] for a in old['source_roles'] if a['split']=='fit' and a['phase']=='prefill'}
 assert len(selected)==32
 meta=[];X=[];Y=[];native_ids=[];native_w=[];raw_hashes={}
 for i,q in enumerate(plan['rows']):
  if q['id'] not in selected:continue
  assert q['split']=='fit' and q['id'] in line
  a=line[q['id']];assert a['direction']==q['direction'] and a['source_sha256']==q['source_sha256'] and a['article']==q['group']
  assert a['response_start']==len(q['prompt_ids']) and a['prompt_sha256']==H.sha256(np.asarray(q['prompt_ids'],dtype='<i4').tobytes()).hexdigest()
  f=A/'fusion'/f'{i}-1.bin';key=str(f.relative_to(D));h=cap['files'][key]['sha256'];assert h==old['capture_hashes'][key] and sha(f)==h
  z=parse_prefill(f,q);raw_hashes[key]=h
  meta.append(dict(id=a['id'],direction=a['direction'],source_sha256=a['source_sha256'],prior_target_provider=a['teacher'],role='EXPOSED_ARCHIVE_SOURCE_ONLY_DIAGNOSTIC',phase='prefill'))
  X.append(z[f'ffn_norm-{L}']);Y.append(z[f'ffn_moe_out-{L}']);native_ids.append(z[f'ffn_moe_topk-{L}'].astype(int));native_w.append(z[f'ffn_moe_weights_scaled-{L}'])
 assert C.Counter(a['direction'] for a in meta)=={'zh-my':16,'my-zh':16}
 X=np.stack(X).astype(np.float32);Y=np.stack(Y).astype(np.float32);native_ids=np.stack(native_ids);native_w=np.stack(native_w)
 assert X.shape==Y.shape==(32,2048)
 # Fresh full source payload readback, not a model load/inference.
 files={'T':(R/'r30-fast-teacher-v1/k128-q4_k_m.gguf','5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619'),'S':(D/'anchor-fusion-v1/k64-q4mp.gguf','a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')}
 for f,h in files.values():assert sha(f)==h
 print('ARCHIVE_AND_MODELS_VERIFIED',len(meta),flush=True)
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 ts={a:{t.name:t for t in gguf.GGUFReader(f).tensors} for a,(f,h) in files.items()}
 assert all(len(v)==766 for v in ts.values())
 mask=read(R/'r28-mask-design/out/mask-robust64.json','b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3');keep=(mask.get('kept') or mask)[str(L)];assert len(set(keep))==64
 pre=f'blk.{L}.';used={};times={};counts={}
 def raw(a,name,i=None):
  t=ts[a][pre+name];v=t.data if i is None else t.data[i];used[f'{a}/{name}/{i}']=H.sha256(v.tobytes()).hexdigest()
  x=gguf.quants.dequantize(v,t.tensor_type).astype(np.float32,copy=False);assert np.isfinite(x).all();return x
 def route(a):
  w=raw(a,'ffn_gate_inp.weight');b=raw(a,'exp_probs_b');z=X@w.T;p=1/(1+np.exp(-np.clip(z,-80,80)));sc=p+b
  ids=np.argsort(-sc,axis=1,kind='stable')[:,:8];v=np.take_along_axis(p,ids,axis=1);v=v/v.sum(1,keepdims=True)*2.826
  return ids,v
 def forward(a,ids,w):
  t0=time.monotonic();out=np.zeros_like(X,dtype=np.float64);deleted=np.zeros_like(out)
  for e in sorted(set(ids.ravel())):
   ix=np.where((ids==e).any(1))[0];wt=(w[ix]*(ids[ix]==e)).sum(1);g,u,d=[raw(a,f'ffn_{tag}_exps.weight',int(e)) for tag in ('gate','up','down')]
   assert g.shape==u.shape==(768,2048) and d.shape==(2048,768)
   G=X[ix]@g.T;U=X[ix]@u.T;v=((G/(1+np.exp(-np.clip(G,-80,80))))*U)@d.T;v=v.astype(np.float64)*wt[:,None]
   out[ix]+=v
   if a=='T' and int(e) not in keep:deleted[ix]+=v
  times[a]=time.monotonic()-t0;counts[a]=len(set(ids.ravel()))
  return out,deleted
 ti,tw=route('T');si,sw=route('S')
 assert all(set(a)==set(b) for a,b in zip(si,native_ids))
 max_w=max(abs(float(sw[i,j])-float(native_w[i,list(native_ids[i]).index(e)])) for i in range(32) for j,e in enumerate(si[i]));assert max_w<=.005
 T,Dn=forward('T',ti,tw);S,_=forward('S',si,sw);Rr=T-S-Dn
 norm=lambda x:np.linalg.norm(x,axis=1)
 bridge=norm(Y-S)/np.maximum(norm(Y),1e-30);assert bridge.max()<=.15
 assert np.max(np.abs(T-S-Dn-Rr))<1e-10
 E=T-S;en=norm(E);tn=np.maximum(norm(T),1e-30)
 rows=[]
 for i,a in enumerate(meta):
  ids=[int(e) for e in ti[i] if e not in keep];dc=int(len(ids));mass=float(sum(w for e,w in zip(ti[i],tw[i]) if int(e) not in keep)/2.826)
  rows.append({**a,'deleted_experts':dc,'teacher_deleted_mass':mass,'D_norm_over_T':float(norm(Dn)[i]/tn[i]),'R_norm_over_T':float(norm(Rr)[i]/tn[i]),'gap_norm_over_T':float(en[i]/tn[i]),'half_donor_remaining_ratio':float(norm(E-.5*Dn)[i]/max(en[i],1e-30)) if en[i]>1e-8 else None,'full_donor_remaining_ratio':float(norm(Rr)[i]/max(en[i],1e-30)) if en[i]>1e-8 else None,'native_bridge':float(bridge[i])})
 stats={}
 for d in ('zh-my','my-zh'):
  a=[x for x in rows if x['direction']==d];v=[x for x in a if x['half_donor_remaining_ratio'] is not None]
  stats[d]={'sources':len(a),'nonzero_D_sources':sum(x['D_norm_over_T']>1e-6 for x in a),'nonzero_R_sources':sum(x['R_norm_over_T']>1e-6 for x in a),'mean_deleted_expert_calls':float(np.mean([x['deleted_experts'] for x in a])),'mean_D_norm_over_T':float(np.mean([x['D_norm_over_T'] for x in a])),'mean_R_norm_over_T':float(np.mean([x['R_norm_over_T'] for x in a])),'mean_gap_norm_over_T':float(np.mean([x['gap_norm_over_T'] for x in a])),'mean_half_donor_remaining_ratio':float(np.mean([x['half_donor_remaining_ratio'] for x in v])),'mean_full_donor_remaining_ratio':float(np.mean([x['full_donor_remaining_ratio'] for x in v])),'half_donor_improved_sources':sum(x['half_donor_remaining_ratio']<1 for x in v)}
 out={'status':'ACTUAL_ARCHIVED_SOURCE_PREFILL_SAME_STATE_DIAGNOSTIC_NOT_ADMISSION','layer':L,'model_sha256':{a:h for a,(f,h) in files.items()},'rights_sha256':m['rights_sha256'],'source_rights_basis':'prior Owner source attestation only; no external target/teacher output consumed; new legal train eligibility still required','capture_hashes':raw_hashes,'weight_hashes':used,'stats':stats,'rows':rows,'bridge_max':float(bridge.max()),'router_weight_delta_max':max_w,'batch_expert_compute_seconds':times,'distinct_expert_slots':counts,'extra_donor_mac_per_expert_token':3*768*2048,'max_extra_calls_per_token':8,'seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'limits':['Historical exposed R35 source-only prefill, no forced target, no new inference/gradient/training/held evaluation','D is privileged local diagnostic, R includes retained/router mismatch; alpha=.5 is fixed illustrative diagnostic, not schedule selection','Batch dequantization wall time is not current-state per-step training cost; no legal new fit admission or D02 PASS','No decode evidence; task-grounded failure link remains historical and not isolated causal semantic ownership.']}
 with (O/'result.json').open('x') as f:json.dump(out,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
 print('D01_ACTUAL',json.dumps({'stats':stats,'bridge_max':out['bridge_max'],'seconds':out['seconds'],'peak_rss_kib':out['peak_rss_kib'],'sha256':sha(O/'result.json')},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
