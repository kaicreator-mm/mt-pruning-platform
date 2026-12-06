"""R33 C01 prospective complement screen, one frozen candidate.
Fit only on deterministic 32 of 128 earlier TRAIN captures, evaluate same fixed
mask on old 32 dev + new 20 outcome-linked Primary-Fusion paths. No holdout tuning.
Teacher full same-state output is a local proxy, not translation quality.
"""
import collections as C, hashlib, json, pathlib as P, struct, sys, math
import numpy as np
import r33_evidence_import as base
R=base.R;D=base.D;O=R/'r33-evidence-v1';A=D/'ngram-fusion-structure-v1';N=O/'b02-outcome-myzh-v1';T=O/'c01-complement-v1'
LAYERS=[3,6,15]
FUSION=D/'anchor-fusion-v1/k64-q4mp.gguf';PRIMARY=D/'i56-primary-transfer-v1/primary_fusion.gguf';TEACHER=R/'r30-fast-teacher-v1/k128-q4_k_m.gguf'
FH=base.PINS['fusion'];PH='14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e';TH=base.PINS['teacher']
MP='0a819154c0306d3208220f05d8334d706cf99797964e014706a37c179207aefc'
def load_mask(path,pin):
 x=base.js(path,pin);x=x.get('kept') or x
 assert set(x)==set(map(str,range(1,48))) and all(len(v)==len(set(v))==64 and all(0<=e<128 for e in v) for v in x.values());return x
def trace(f,q,layers,selected):
 b=f.read_bytes();n=len(q['prompt_ids']);p=q['prefix'];assert struct.unpack_from('<6i',b)==(0x52333231,120832,n,n+len(p),64,1)
 off=24;pos=0;out=[];loss=[];counts=C.Counter()
 want={f'{tag}-{l}' for l in layers for tag in ('ffn_norm','ffn_moe_out','ffn_moe_topk','ffn_moe_weights_scaled')}
 while True:
  a,=struct.unpack_from('<i',b,off);off+=4
  if a==-1:break
  k,nt=struct.unpack_from('<2i',b,off);off+=8;assert a==pos and nt==378 and k==(min(32,n-pos) if pos<n else 1);pos+=k;step=pos-n
  logits=np.frombuffer(b,dtype='<f4',count=120832,offset=off);off+=120832*4
  if 0<=step<len(p):
   assert np.isfinite(logits).all();m=float(logits.max());loss.append(float(np.log(np.exp(logits-m).sum())+m-logits[p[step]]))
  z={}
  for _ in range(nt):
   ln,=struct.unpack_from('<i',b,off);off+=4;tag=b[off:off+ln].decode('ascii');off+=ln;cnt,=struct.unpack_from('<i',b,off);off+=4
   if step in selected and tag in want:z[tag]=np.frombuffer(b,dtype='<f4',count=cnt,offset=off).copy()
   off+=4*cnt
  if step in selected:
   assert set(z)==want and all(np.isfinite(v).all() for v in z.values())
   out.append((step,z))
 assert off==len(b) and pos==n+len(p) and len(loss)==len(p) and len(out)==len(selected)
 return out,float(np.mean(loss))
def pos(q):return sorted({0,len(q['prefix'])//2,max(0,len(q['prefix'])-1)})
def route(prob,score,mask):
 a=np.array(sorted(mask),dtype=int);ids=a[np.argsort(-score[:,a],axis=1,kind='stable')[:,:8]]
 w=np.take_along_axis(prob,ids,axis=1);return ids,w/w.sum(1,keepdims=True)*2.826
def combine(ids,w,Y,idx):
 x=np.array([[idx[int(e)] for e in row] for row in ids])
 return (Y[np.arange(len(ids))[:,None],x]*w[:,:,None]).sum(1)
def errors(target,output):
 return np.linalg.norm(target-output,axis=1)/np.maximum(np.linalg.norm(target,axis=1),1e-30)
def source_stats(err,metadata,split):
 out={}
 for i,m in enumerate(metadata):
  if m['split']==split:out.setdefault((m['direction'],m['id']),[]).append(float(err[i]))
 return {k:float(np.mean(v)) for k,v in out.items()}
def summary(a,b,meta,split):
 aa=source_stats(a,meta,split);bb=source_stats(b,meta,split);assert aa.keys()==bb.keys()
 out={}
 for d in sorted({k[0] for k in aa}):
  ks=[k for k in aa if k[0]==d];x=np.array([aa[k] for k in ks]);y=np.array([bb[k] for k in ks])
  out[d]=dict(n=len(x),base=float(x.mean()),candidate=float(y.mean()),relative_gain=float(1-y.mean()/max(x.mean(),1e-30)),improved=int((y<x).sum()),max_relative_worsening=float(np.max((y-x)/np.maximum(x,1e-6))))
 return out
def greedy(initial,other,score,prob,Y,idx,target,meta):
 # Candidate swaps only from exact two-anchor union, never invent an expert.
 # Fit arrays only: no dev/outcome data flows into choice.
 mask=set(initial);history=[];initial_err=errors(target,combine(*route(prob,score,mask),Y,idx));err=initial_err
 for _ in range(4):
  best=None
  for e in sorted(set(other)-mask):
   for f in sorted(mask-set(other)):
    trial=mask-{f}|{e};v=errors(target,combine(*route(prob,score,trial),Y,idx))
    st=summary(err,v,meta,'fit')
    if any(x['relative_gain']<.005 or x['max_relative_worsening']>.10 for x in st.values()):continue
    g=min(x['relative_gain'] for x in st.values());key=(g,-e,-f)
    if best is None or key>best[0]:best=(key,e,f,v,st)
  if best is None:break
  _,e,f,err,st=best;mask=mask-{f}|{e};history.append(dict(add=e,remove=f,fit=st))
 return sorted(mask),history,initial_err
def main():
 import gguf
 p=base.js(A/'plan.json',base.PINS['plan']);c=base.js(A/'capture-complete.json',base.PINS['capture'])
 q=base.js(N/'plan.json','47c18f66539ce66b1aefe7b0d6e5dd3abbbd57717112b8bada9a3b15fdb000a0')
 n=base.js(N/'capture-complete.json','fc39d98b1e0749dfb56d7c1e44f3c7c4472b1205c4ee07d8da8f5e9d2aad45d2');assert n['plan_sha256']==base.sha(N/'plan.json') and len(n['files'])==40
 masks={'fusion':load_mask(R/'r28-mask-design/out/mask-robust64.json',base.PINS['mask']),'primary':load_mask(R/'r31-k64-small-v1/mask-primary-K64-v2.json',MP)}
 for path,h in [(FUSION,FH),(PRIMARY,PH),(TEACHER,TH)]:assert base.sha(path)==h
 chosen=set()
 for d in ('zh-my','my-zh'):
  z=sorted([x for x in p['rows'] if x['split']=='fit' and x['direction']==d],key=lambda x:hashlib.sha256(('r33-c01-fit-127:'+x['id']).encode()).hexdigest())
  assert len(z)==64;chosen.update(x['id'] for x in z[:16])
 assert len(chosen)==32 and not chosen&{x['id'] for x in q['rows']}
 metadata=[];states=[];raw_hashes={};outcomes=[]
 for i,x in enumerate(p['rows']):
  if x['split']=='fit' and x['id'] not in chosen:continue
  f=A/'fusion'/f'{i}-1.bin';rel=str(f.relative_to(D));h=c['files'][rel]['sha256'];assert base.sha(f)==h;raw_hashes[rel]=h
  z,_=trace(f,x,LAYERS,pos(x))
  for step,ts in z:metadata.append(dict(id=x['id'],direction=x['direction'],split='fit' if x['split']=='fit' else 'dev',arm='fusion',step=step,role=None,verdict=None));states.append(ts)
 # Capture full reference path NLL, both models. Functional screen uses Primary
 # states, and reconstructs both arms on their own identical-source selected states.
 for i,x in enumerate(q['rows']):
  row=dict(id=x['id'],role=x['role'],fusion=x['fusion'],primary=x['primary_fusion'],teacher=x['teacher'])
  for arm in ('fusion','primary'):
   rel=f'{arm}/{i}-1.bin';f=N/rel;h=n['files'][rel]['sha256'];assert base.sha(f)==h;raw_hashes['outcome/'+rel]=h
   z,nll=trace(f,x,LAYERS,pos(x));row[arm+'_nll']=nll
   for step,ts in z:metadata.append(dict(id=x['id'],direction='my-zh',split='outcome' if arm=='primary' else 'outcome_fusion',arm=arm,step=step,role=x['role'],verdict=x['primary_fusion']));states.append(ts)
  outcomes.append(row)
 print('STATES',len(states),'raw_files',len(raw_hashes),flush=True)
 ts={a:{t.name:t for t in gguf.GGUFReader(f).tensors} for a,f in [('fusion',FUSION),('primary',PRIMARY),('teacher',TEACHER)]}
 assert all(len(t)==766 for t in ts.values())
 used={}
 def raw(a,name,i=None):
  t=ts[a][name];v=t.data if i is None else t.data[i];used[f'{a}/{name}/{i}']=hashlib.sha256(v.tobytes()).hexdigest()
  x=gguf.quants.dequantize(v,t.tensor_type).astype(np.float32,copy=False);assert np.isfinite(x).all();return x
 def expert(a,l,i,X):
  mats=[raw(a,f'blk.{l}.ffn_{tag}_exps.weight',i) for tag in ('gate','up','down')]
  assert [x.shape for x in mats]==[(768,2048),(768,2048),(2048,768)]
  G=X@mats[0].T;U=X@mats[1].T
  return ((G/(1+np.exp(-np.clip(G,-80,80))))*U)@mats[2].T
 fit=np.array([i for i,m in enumerate(metadata) if m['split']=='fit'])
 fm=[metadata[i] for i in fit];results=[];candidate_masks={k:list(v) for k,v in masks['primary'].items()};errors_all=[];rows=[]
 for l in LAYERS:
  k=str(l);pre=f'blk.{l}.';X=np.stack([r['ffn_norm-'+k] for r in states])
  assert X.shape==(len(states),2048)
  # Use exact anchor router rows, verify common original IDs are byte-identical.
  union=sorted(set(masks['fusion'][k])|set(masks['primary'][k]));idx={e:i for i,e in enumerate(union)}
  W=np.zeros((128,2048),np.float32);B=np.zeros(128,np.float32)
  aw={a:raw(a,pre+'ffn_gate_inp.weight') for a in masks};ab={a:raw(a,pre+'exp_probs_b') for a in masks}
  for e in union:
   a='primary' if e in masks['primary'][k] else 'fusion';i=masks[a][k].index(e);W[e]=aw[a][i];B[e]=ab[a][i]
   if e in masks['fusion'][k] and e in masks['primary'][k]:
    j=masks['fusion'][k].index(e);assert np.array_equal(W[e],aw['fusion'][j]) and B[e]==ab['fusion'][j]
    for tag in ('gate','up','down'):
     name=pre+f'ffn_{tag}_exps.weight';assert np.array_equal(ts['primary'][name].data[i],ts['fusion'][name].data[j])
  prob=1/(1+np.exp(-np.clip(X@W.T,-80,80)));score=prob+B
  wt=raw('teacher',pre+'ffn_gate_inp.weight');bt=raw('teacher',pre+'exp_probs_b');tp=1/(1+np.exp(-np.clip(X@wt.T,-80,80)));ti,tw=route(tp,tp+bt,range(128))
  target=np.zeros_like(X)
  for e in sorted(set(ti.ravel())):
   ix=np.where((ti==e).any(1))[0];v=expert('teacher',l,int(e),X[ix]);target[ix]+=v*(tw[ix]*(ti[ix]==e)).sum(1)[:,None]
  Y=np.empty((len(X),len(union),2048),np.float32)
  for e in union:
   a='primary' if e in masks['primary'][k] else 'fusion';Y[:,idx[e]]=expert(a,l,masks[a][k].index(e),X)
  actual_error=[]
  for a in masks:
   ids,w=route(prob,score,masks[a][k]);y=combine(ids,w,Y,idx)
   sel=[i for i,m in enumerate(metadata) if m['arm']==a]
   for i in sel:
    z=states[i];local=z['ffn_moe_topk-'+k];actual=[masks[a][k][int(e)] for e in local]
    assert set(actual)==set(ids[i]),(a,l,i,'route')
    obs=z['ffn_moe_out-'+k];actual_error.append(float(np.linalg.norm(obs-y[i])/max(np.linalg.norm(obs),1e-30)))
  bridge=max(actual_error);assert bridge<=.15,(l,bridge)
  # Fit only. Reordered original-ID layout is accounted for, common rows identical.
  candidate,hist,_=greedy(masks['primary'][k],masks['fusion'][k],score[fit],prob[fit],Y[fit],idx,target[fit],fm)
  # Preserve original primary slot order; replace removed IDs by ordered new IDs.
  removed=set(masks['primary'][k])-set(candidate);added=iter(sorted(set(candidate)-set(masks['primary'][k])))
  cand=[next(added) if e in removed else e for e in masks['primary'][k]]
  assert len(cand)==len(set(cand))==64 and set(cand)==set(candidate)
  candidate_masks[k]=cand
  a=errors(target,combine(*route(prob,score,masks['primary'][k]),Y,idx));b=errors(target,combine(*route(prob,score,cand),Y,idx))
  if hist:errors_all.append((a,b))
  results.append(dict(layer=l,swaps=hist,bridge_max=bridge,fit=summary(a,b,metadata,'fit'),dev=summary(a,b,metadata,'dev'),outcome=summary(a,b,metadata,'outcome')))
  for i,m in enumerate(metadata):rows.append(dict(m,layer=l,base=float(a[i]),candidate=float(b[i])))
  print('LAYER',l,'swaps',len(hist),'bridge',bridge,'fit',results[-1]['fit'],'dev',results[-1]['dev'],flush=True)
 if errors_all:
  a=np.mean([x[0] for x in errors_all],axis=0);b=np.mean([x[1] for x in errors_all],axis=0)
  dev=summary(a,b,metadata,'dev');out=source_stats(a,metadata,'outcome');new=source_stats(b,metadata,'outcome')
  protection={m['id'] for m in metadata if m['split']=='outcome' and m['verdict']=='P'};fail={m['id'] for m in metadata if m['split']=='outcome' and m['verdict']=='F'}
  def cohort(ids):
   x=np.array([out['my-zh',k] for k in sorted(ids)]);y=np.array([new['my-zh',k] for k in sorted(ids)])
   return dict(n=len(x),relative_gain=float(1-y.mean()/max(x.mean(),1e-30)),max_relative_worsening=float(np.max((y-x)/np.maximum(x,1e-6))))
  protected=cohort(protection);failed=cohort(fail)
  admitted=all(v['relative_gain']>=0 and v['max_relative_worsening']<=.10 for v in dev.values()) and max(v['relative_gain'] for v in dev.values())>=.005 and protected['relative_gain']>=0 and protected['max_relative_worsening']<=.05 and failed['relative_gain']>=.01
 else:dev={};protected={};failed={};admitted=False
 T.mkdir(mode=0o700);mask_sha=base.dump(T/'candidate-mask.json',{'kept':candidate_masks})
 result=dict(status='ACTUAL_C01_TWO_ANCHOR_COMPLEMENT_SCREEN',admitted=admitted,mask_sha256=mask_sha,layers=results,dev=dev,protected=protected,failed=failed,fit_sources=sorted(chosen),outcomes=outcomes,rows=rows,raw_hashes=raw_hashes,weight_hashes=used,positions=len(states),changed_slots=sum(len(set(candidate_masks[k])-set(masks['primary'][k])) for k in candidate_masks),limits='One fit-only candidate, at most4 swaps per fixed layer. Actual local full-teacher same-state approximation, old dev and exposed outcome sources readback; not free generation or native200. No post-holdout pruning of layers or tuning. If admitted, physical exact donor-row export then actual prospective translation required.')
 print('RESULT',base.dump(T/'result.json',result),json.dumps({k:v for k,v in result.items() if k in ('status','admitted','mask_sha256','dev','protected','failed','positions','changed_slots','layers')},ensure_ascii=False),flush=True)
if __name__=='__main__':
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));main()
