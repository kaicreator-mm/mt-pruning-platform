"""New same-state K4/K6/K8 diagnostic on bounded historical fit-only traces.
No new inference; no current evaluation consumed; no new fitting."""
import hashlib,json,pathlib as P,sys,time,collections
import numpy as np
from r33_loop_replay_contract import read_trace,route_weight_bridge
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';A=D/'ngram-fusion-structure-v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for v in iter(lambda:f.read(8<<20),b''):h.update(v)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h
def run():
 t=time.monotonic()
 pin(A/'plan.json','f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87')
 pin(A/'capture-complete.json','ea20bd1502fe6ebbd9e0e4b0592f189eb4b3afd6ef2d56055e7cef34acf5b6b2')
 model=D/'anchor-fusion-v1/k64-q4mp.gguf';pin(model,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
 mask=R/'r28-mask-design/out/mask-robust64.json';pin(mask,'b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3')
 bank=json.loads(mask.read_text())['18']
 p=json.loads((A/'plan.json').read_text());c=json.loads((A/'capture-complete.json').read_text())
 chosen=set()
 for d in ('zh-my','my-zh'):
  rows=sorted([q for q in p['rows'] if q['split']=='fit' and q['direction']==d],key=lambda q:hashlib.sha256(('r33-c01-fit-127:'+q['id']).encode()).hexdigest())
  assert len(rows)==64;chosen.update(q['id'] for q in rows[:8])
 assert len(chosen)==16
 meta=[];states=[];raw={}
 for i,q in enumerate(p['rows']):
  if q['id'] not in chosen:continue
  assert q['split']=='fit'
  f=A/'fusion'/f'{i}-1.bin';h=c['files'][str(f.relative_to(D))]['sha256'];pin(f,h);raw[str(f.relative_to(R))]=h
  pos=sorted({0,len(q['prefix'])//2,len(q['prefix'])-1})
  assert len(pos)==3
  for step,z in read_trace(f,q,[18],pos)[0]:
   meta.append({'group_sha256':hashlib.sha256(q['id'].encode()).hexdigest(),'direction':q['direction'],'position':step});states.append(z)
 assert len(raw)==16 and len(states)==48
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 a={x.name:x for x in gguf.GGUFReader(model).tensors};pre='blk.18.'
 def dq(name,i=None):
  x=a[pre+name];v=x.data if i is None else x.data[i]
  z=gguf.quants.dequantize(v,x.tensor_type).astype(np.float32,copy=False);assert np.isfinite(z).all();return z
 X=np.stack([z['ffn_norm-18'] for z in states]);obs=np.stack([z['ffn_moe_out-18'] for z in states])
 p=1/(1+np.exp(-np.clip(X@dq('ffn_gate_inp.weight').T,-80,80)))
 score=p+dq('exp_probs_b')
 ids=np.argsort(-score,axis=1,kind='stable')[:,:8]
 w=np.take_along_axis(p,ids,axis=1);w=w/w.sum(1,keepdims=True)*2.826
 ci=np.stack([z['ffn_moe_topk-18'] for z in states]);cw=np.stack([z['ffn_moe_weights_scaled-18'] for z in states])
 bridge=route_weight_bridge(ids,w,ci,cw)
 # Compute each routed expert contribution once, not 3 model passes.
 Y=np.zeros((len(states),8,2048),dtype=np.float32)
 for e in sorted(set(ids.ravel())):
  ii,jj=np.where(ids==e);xx=X[ii]
  g=xx@dq('ffn_gate_exps.weight',int(e)).T;u=xx@dq('ffn_up_exps.weight',int(e)).T
  Y[ii,jj]=((g/(1+np.exp(-np.clip(g,-80,80))))*u)@dq('ffn_down_exps.weight',int(e)).T
 def mix(k):
  ww=w[:,:k]/w[:,:k].sum(1,keepdims=True)*2.826
  return (Y[:,:k]*ww[:,:,None]).sum(1)
 y8=mix(8)
 def rel(a,b):return np.linalg.norm(a-b,axis=1)/np.maximum(np.linalg.norm(a,axis=1),1e-30)
 b=rel(obs,y8);assert float(b.max())<=.15
 err={k:rel(y8,mix(k)) for k in (4,6)}
 # A priori diagnostic <=5% routed amplitude error; no quality or calibration PASS.
 rows=[]
 for i,m in enumerate(meta):
  rows.append(dict(m,expert_original_ids=[bank[int(j)] for j in ids[i]],top8_weights=w[i].tolist(),relative_output_norm_error={str(k):float(v[i]) for k,v in err.items()},omitted_mass={str(k):float(w[i,k:].sum()/w[i].sum()) for k in (4,6)}))
 s={}
 for d in ('zh-my','my-zh'):
  ix=[i for i,m in enumerate(meta) if m['direction']==d];assert len(ix)==24
  s[d]={str(k):{'positions':len(ix),'mean_relative_error':float(v[ix].mean()),'max_relative_error':float(v[ix].max()),'positions_le_5pct':int((v[ix]<=.05).sum()),'groups_all_positions_le_5pct':sum(all(v[i]<=.05 for i in ix if meta[i]['group_sha256']==g) for g in {meta[i]['group_sha256'] for i in ix})} for k,v in err.items()}
 old=R/'r29-depth312/result.json';pin(old,'ad3dfe09821aaa4b23e6d2fab84255b936d34db24f0992fd94a8839122060598')
 h=json.loads(old.read_text())
 oldscores={d:{k:v['score'] for k,v in h['directions'][d].items()} for d in ('zh-my','my-zh')}
 return {'status':'ACTUAL_HISTORICAL_FIT_ROUTE_AMPLITUDE_DIAGNOSTIC','layer':18,'source_groups':16,'positions':48,'raw_hashes':raw,'route_weight_bridge_max':bridge,'captured_moe_bridge_max':float(b.max()),'rows':rows,'summary':s,'historical_r29_scores':oldscores,'historical_r29_sha256':sha(old),'historical_r33_top4_quality_negative':'EXP270/271 exact configuration closed','current_calibration':'NOT_ESTABLISHED','current_evaluation_rows':0,'new_model_requests':0,'wall_seconds':round(time.monotonic()-t,3),'limits':'Historical fit states only, same-state expert output amplitude, not quality, not calibrated on current F11, not native sparse kernel. Real new Top6 diagnostic, no held tuning.'}
if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False))
