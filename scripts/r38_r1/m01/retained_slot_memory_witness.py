"""One retained slot, historical fit-only same-state counterfactual.
Ephemeral leave-one-group-out diagnostic, not a trained Engram or model.
"""
import collections,hashlib,json,pathlib as P,sys,time
import numpy as np
from r33_loop_replay_contract import read_trace,route_weight_bridge
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';A=D/'ngram-fusion-structure-v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h
def removal_mapping(bank,slot):
 if len(bank)!=64 or len(set(bank))!=64 or not 0<=slot<64:raise ValueError("bad bank or slot")
 return {'removed_slot':slot,'removed_original_id':bank[slot],'remaining_original_ids':[e for i,e in enumerate(bank) if i!=slot],'old_to_new_slot':{str(i):i-int(i>slot) for i in range(64) if i!=slot}}
def decomposition(full,removed_contribution,without):
 # Full-minus-removed gap = deleted D + retained/reroute R.
 R=full-removed_contribution-without
 return removed_contribution,R,full-without
def run():
 t=time.monotonic()
 pin(A/'plan.json','f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87')
 pin(A/'capture-complete.json','ea20bd1502fe6ebbd9e0e4b0592f189eb4b3afd6ef2d56055e7cef34acf5b6b2')
 model=D/'anchor-fusion-v1/k64-q4mp.gguf';pin(model,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
 mask=R/'r28-mask-design/out/mask-robust64.json';pin(mask,'b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3');bank=json.loads(mask.read_text())['18']
 p=json.loads((A/'plan.json').read_text());c=json.loads((A/'capture-complete.json').read_text())
 chosen=set()
 for d in ('zh-my','my-zh'):
  q=sorted([q for q in p['rows'] if q['split']=='fit' and q['direction']==d],key=lambda q:hashlib.sha256(('r33-c01-fit-127:'+q['id']).encode()).hexdigest())
  assert len(q)==64;chosen.update(q['id'] for q in q[:8])
 meta=[];states=[];raw={}
 for i,q in enumerate(p['rows']):
  if q['id'] not in chosen:continue
  assert q['split']=='fit'
  f=A/'fusion'/f'{i}-1.bin';h=c['files'][str(f.relative_to(D))]['sha256'];pin(f,h);raw[str(f.relative_to(R))]=h
  for step,z in read_trace(f,q,[18],sorted({0,len(q['prefix'])//2,len(q['prefix'])-1}))[0]:
   prefix=q['prompt_ids']+q['prefix'][:step]
   assert len(prefix)>=3
   meta.append({'group':hashlib.sha256(q['id'].encode()).hexdigest(),'direction':q['direction'],'step':step,'keys':{n:tuple(prefix[-n:]) for n in (2,3)}});states.append(z)
 assert len(raw)==16 and len(states)==48
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 a={x.name:x for x in gguf.GGUFReader(model).tensors};pre='blk.18.'
 def dq(name,i=None):
  v=a[pre+name];z=v.data if i is None else v.data[i]
  z=gguf.quants.dequantize(z,v.tensor_type).astype(np.float32,copy=False);assert np.isfinite(z).all();return z
 X=np.stack([z['ffn_norm-18'] for z in states]);obs=np.stack([z['ffn_moe_out-18'] for z in states])
 p=1/(1+np.exp(-np.clip(X@dq('ffn_gate_inp.weight').T,-80,80)));score=p+dq('exp_probs_b')
 ranks=np.argsort(-score,axis=1,kind='stable');ids=ranks[:,:8];w=np.take_along_axis(p,ids,axis=1);w=w/w.sum(1,keepdims=True)*2.826
 ci=np.stack([z['ffn_moe_topk-18'] for z in states]);cw=np.stack([z['ffn_moe_weights_scaled-18'] for z in states])
 bridge=route_weight_bridge(ids,w,ci,cw)
 # Predeclared choose only one slot by balanced source-group activation,
 # tie by total groups then smaller original ID; never choose by outcome.
 support={}
 for e in sorted(set(ids.ravel())):
  support[int(e)]={d:len({m['group'] for i,m in enumerate(meta) if m['direction']==d and e in ids[i]}) for d in ('zh-my','my-zh')}
 e=max(support,key=lambda j:(min(support[j].values()),sum(support[j].values()),-bank[j]))
 drop=np.stack([r[r!=e][:8] for r in ranks]);assert drop.shape==ids.shape and not (drop==e).any()
 dw=np.take_along_axis(p,drop,axis=1);dw=dw/dw.sum(1,keepdims=True)*2.826
 # Reconstruct all actually executed expert outputs once per active state.
 Y={};full=np.zeros_like(X);without=np.zeros_like(X);Dterm=np.zeros_like(X)
 for j in sorted(set(ids.ravel())|set(drop.ravel())):
  ii=np.where(((ids==j)|(drop==j)).any(1))[0];x=X[ii]
  g=x@dq('ffn_gate_exps.weight',int(j)).T;u=x@dq('ffn_up_exps.weight',int(j)).T
  y=((g/(1+np.exp(-np.clip(g,-80,80))))*u)@dq('ffn_down_exps.weight',int(j)).T
  old_w=(w[ii]*(ids[ii]==j)).sum(1);new_w=(dw[ii]*(drop[ii]==j)).sum(1)
  full[ii]+=y*old_w[:,None];without[ii]+=y*new_w[:,None]
  if j==e:Dterm[ii]=y*old_w[:,None]
 def rel(x,y):return np.linalg.norm(x-y,axis=1)/np.maximum(np.linalg.norm(x,axis=1),1e-30)
 b=rel(obs,full);assert b.max()<=.15
 Dterm,Rterm,gap=decomposition(full,Dterm,without)
 closure=float(np.linalg.norm(gap-Dterm-Rterm)/max(np.linalg.norm(gap),1e-30));assert closure<=1e-6
 active=[i for i in range(len(meta)) if e in ids[i]]
 out={};witnesses=[]
 for d in ('zh-my','my-zh'):
  ix=[i for i in active if meta[i]['direction']==d];groups={meta[i]['group'] for i in ix}
  hits=set();rows=[]
  for i in ix:
   m=meta[i];other=[j for j in ix if meta[j]['group']!=m['group']]
   if not other:continue
   # Exact causal key, longest first; unhit falls back to zero. No raw keys exported.
   match=[]
   for n in (3,2):
    match=[j for j in other if meta[j]['keys'][n]==m['keys'][n]]
    if match:break
   target=Dterm[i];norm=max(float(np.linalg.norm(target)),1e-30)
   mean=Dterm[other].mean(0);pred=Dterm[match].mean(0) if match else np.zeros_like(target)
   if match:hits.add(m['group'])
   v={'group':m['group'],'direction':d,'step':m['step'],'cross_group_key_hit':bool(match),'hit_other_groups':len({meta[j]['group'] for j in match}),'mean_error':float(np.linalg.norm(target-mean)/norm),'memory_error':float(np.linalg.norm(target-pred)/norm),'zero_error':1.,'removed_contribution_norm':float(np.linalg.norm(target)),'reroute_norm':float(np.linalg.norm(Rterm[i])),'gap_norm':float(np.linalg.norm(gap[i]))}
   rows.append(v);witnesses.append(v)
  # Source-balanced summary, no position count weighting.
  by={g:[r for r in rows if r['group']==g] for g in groups if any(r['group']==g for r in rows)}
  means={k:float(np.mean([np.mean([r[k] for r in rs]) for rs in by.values()])) if by else None for k in ('memory_error','mean_error','zero_error')}
  out[d]={'active_positions':len(ix),'active_groups':len(groups),'cross_group_hit_groups':len(hits),'source_balanced_errors':means,'local_gate':bool(len(groups)>=4 and len(hits)>=2 and means['memory_error'] is not None and means['memory_error']<min(means['mean_error'],1.0))}
 mapping=removal_mapping(bank,e);assert len(mapping['remaining_original_ids'])==63 and mapping['removed_original_id'] not in mapping['remaining_original_ids']
 return {'status':'ACTUAL_ONE_SLOT_MIGRATION_LOCAL_SIGNAL' if all(v['local_gate'] for v in out.values()) else 'ACTUAL_ONE_SLOT_MIGRATION_NO_SUPPORTED_MEMORY_SIGNAL','layer':18,'mapping':mapping,'support_selection':'max minimum directional fit group activation; tie total support, then smaller original ID; one slot','selection_groups':support[e],'source_groups':16,'positions':48,'raw_hashes':raw,'route_weight_bridge':bridge,'captured_moe_bridge_max':float(b.max()),'decomposition_relative_closure':closure,'direction_results':out,'witnesses':witnesses,'current_fit_or_eval_rows_consumed':0,'teacher':'exact current Fusion full same hidden state, not new K128 inference','training':'NOT_RUN','model_execution':'NOT_RUN','physical_remove_export':'NOT_RUN','wall_seconds':round(time.monotonic()-t,3),'limits':'Archived fit diagnostic only, ephemeral leave-one-group-out exact token suffix D prediction vs other-group mean/zero. Not Engram table fitting, not current F11, no semantic ownership or actual full sentence improvement, no removal runtime or model qualification. No raw texts/keys exported.'}
if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False))
