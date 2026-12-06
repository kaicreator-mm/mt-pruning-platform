"""L02 research followup: budget-preserving complementary FFN local replay, not a native candidate."""
import struct
import hashlib,json,sys
import numpy as np
import r33_c01_complement as c
from r33_loop_budget_core import split_budget, proxy_gate
b=c.base
L=(18,)
OUT=c.O/'loop-budget-replay-v1'
def trace_with_residual(f,q,layers,selected):
 b=f.read_bytes();n=len(q['prompt_ids']);p=q['prefix'];assert struct.unpack_from('<6i',b)==(0x52333231,120832,n,n+len(p),64,1)
 off=24;pos=0;out=[];loss=[];
 want={f'{tag}-{l}' for l in layers for tag in ('ffn_norm','ffn_moe_out','ffn_moe_topk','ffn_moe_weights_scaled','l_out')}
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
def main():
    import gguf
    p=b.js(c.A/'plan.json',b.PINS['plan']); comp=b.js(c.A/'capture-complete.json',b.PINS['capture'])
    q=b.js(c.N/'plan.json','47c18f66539ce66b1aefe7b0d6e5dd3abbbd57717112b8bada9a3b15fdb000a0')
    n=b.js(c.N/'capture-complete.json','fc39d98b1e0749dfb56d7c1e44f3c7c4472b1205c4ee07d8da8f5e9d2aad45d2')
    assert n['plan_sha256']==b.sha(c.N/'plan.json')
    for f,h in ((c.FUSION,c.FH),(c.TEACHER,c.TH)):assert b.sha(f)==h
    mask=c.load_mask(c.R/'r28-mask-design/out/mask-robust64.json',b.PINS['mask'])
    picked=set()
    for d in ('zh-my','my-zh'):
        v=sorted((x for x in p['rows'] if x['split']=='fit' and x['direction']==d),key=lambda x:hashlib.sha256(('r33-c01-fit-127:'+x['id']).encode()).hexdigest())
        assert len(v)==64;picked.update(x['id'] for x in v[:16])
    assert len(picked)==32 and not picked&{x['id'] for x in q['rows']}
    assert len(q['rows'])==20 and len({x['id'] for x in q['rows']})==20
    assert sum(x['fusion']=='P' for x in q['rows'])==8
    assert not {x['id'] for x in p['rows']}&{x['id'] for x in q['rows']}
    meta=[];states=[];raw={}
    def read(f,x,split,h,verdict=None):
        assert b.sha(f)==h;raw[str(f.relative_to(c.R))]=h
        z,_=trace_with_residual(f,x,L,c.pos(x))
        for step,v in z:
            meta.append(dict(id=x['id'],direction=x['direction'],split=split,verdict=verdict,step=step));states.append(v)
    for i,x in enumerate(p['rows']):
        if x['split']=='fit' and x['id'] not in picked:continue
        assert x['split'] in ('fit','holdout')
        f=c.A/'fusion'/f'{i}-1.bin';read(f,x,'fit' if x['split']=='fit' else 'dev',comp['files'][str(f.relative_to(c.D))]['sha256'])
    for i,x in enumerate(q['rows']):
        f=c.N/'fusion'/f'{i}-1.bin';read(f,x,'outcome',n['files'][f'fusion/{i}-1.bin']['sha256'],x['fusion'])
    assert len(raw)==84 and len(meta)==len(states)==252
    t={a:{v.name:v for v in gguf.GGUFReader(f).tensors} for a,f in [('fusion',c.FUSION),('teacher',c.TEACHER)]}
    l=18;k=str(l);pre=f'blk.{l}.'
    def dq(a,name,i=None):
        v=t[a][name];z=v.data if i is None else v.data[i]
        x=gguf.quants.dequantize(z,v.tensor_type).astype(np.float32,copy=False);assert np.isfinite(x).all();return x
    def mlp(g,u,d,X):
        G=X@g.T;U=X@u.T
        return ((G/(1+np.exp(-np.clip(G,-80,80))))*U)@d.T
    def shared(a,X):
        return mlp(*[dq(a,pre+f'ffn_{tag}_shexp.weight') for tag in ('gate','up','down')],X)
    def routed(a,X,ids,w):
        out=np.zeros_like(X)
        for e in sorted(set(ids.ravel())):
            j=np.where((ids==e).any(1))[0]
            v=mlp(*[dq(a,pre+f'ffn_{tag}_exps.weight',int(e)) for tag in ('gate','up','down')],X[j])
            out[j]+=v*(w[j]*(ids[j]==e)).sum(1)[:,None]
        return out
    def probs(a,X):
        p=1/(1+np.exp(-np.clip(X@dq(a,pre+'ffn_gate_inp.weight').T,-80,80)))
        return p,p+dq(a,pre+'exp_probs_b')
    def route(a,X,n):
        p,s=probs(a,X);ids=np.argsort(-s,axis=1,kind='stable')[:,:n]
        w=np.take_along_axis(p,ids,axis=1);return ids,w/w.sum(1,keepdims=True)*2.826
    def rel(a,b):
        return np.linalg.norm(a-b,axis=1)/np.maximum(np.linalg.norm(a,axis=1),1e-30)
    X=np.stack([v['ffn_norm-'+k] for v in states]);obs=np.stack([v['ffn_moe_out-'+k] for v in states]);end=np.stack([v['l_out-'+k] for v in states])
    ids,w=route('fusion',X,8)
    assert all(set(z)==set(int(e) for e in v['ffn_moe_topk-'+k]) for z,v in zip(ids,states))
    y8=routed('fusion',X,ids,w);s0=shared('fusion',X)
    bridge=rel(obs,y8);assert float(bridge.max())<=.15
    # Residual inferred from captured layer output and observed MoE plus reconstructed shared MLP.
    # Verify its normalized state before any counterfactual; not an exact original residual capture.
    h0=end-obs-s0;normw=dq('fusion',pre+'ffn_norm.weight')
    def norm(h):return h/np.sqrt(np.mean(h*h,axis=1,keepdims=True)+1e-5)*normw
    nerr=rel(X,norm(h0));assert float(nerr.max())<=.02,('residual reconstruction',float(nerr.max()))
    ti,tw=route('teacher',X,8);target=routed('teacher',X,ti,tw)+shared('teacher',X)
    base8=y8+s0
    i4,w4=route('fusion',X,4);d4=routed('fusion',X,i4,w4)+s0
    x2=norm(h0+d4);j4,u4=route('fusion',x2,4)
    old=d4+.25*(routed('fusion',x2,j4,u4)+shared('fusion',x2))
    # One distinct fixed candidate: preserve original top8 mixture mass, split four
    # + four without duplication, half shared contribution each, state updated.
    cand,control=split_budget(h0,X,ids,w,
        lambda x,i,v:routed('fusion',x,i,v),lambda x:shared('fusion',x),norm)
    # Exact same-state split reconstruction control, not a candidate.
    assert float(rel(base8,control).max())<1e-5
    arms={'top8':base8,'top4':d4,'old_loop':old,'split_budget':cand}
    err={a:rel(target,y) for a,y in arms.items()}
    summary={a:{split:c.summary(err['top8'],e,meta,split) for split in ('fit','dev','outcome')} for a,e in err.items()}
    for a,s in summary.items():
        assert set(s['dev'])=={'zh-my','my-zh'} and all(q['n']==16 for q in s['dev'].values()) and s['outcome']['my-zh']['n']==20
    comp={s:c.summary(err['old_loop'],err['split_budget'],meta,s) for s in ('fit','dev','outcome')}
    pm=[dict(m,split='protect' if m['split']=='outcome' and m['verdict']=='P' else 'other') for m in meta]
    protected=c.summary(err['top8'],err['split_budget'],pm,'protect')
    passed=proxy_gate(summary['split_budget']['dev'],protected)
    # This is posthoc historical evidence; a local screen cannot admit a deployment.
    result=dict(status='ACTUAL_SCOPED_LOCAL_LOOP_BUDGET_REPLAY',raw_hashes=raw,positions=len(meta),layer=18,bridge_max=float(bridge.max()),inferred_norm_relative_max=float(nerr.max()),split_control_max=float(rel(base8,control).max()),summary_vs_top8=summary,split_vs_old_loop=comp,protected_vs_top8=protected,local_proxy_gate_passed=passed,admitted_for_gpu=False,limits='Posthoc existing historical states, same-state teacher aggregate residual proxy; inferred residual with norm check, not native recurrence. All other layers frozen, 8 distinct calls at L18, no compute reduction at that layer. No candidate admission or new inference.')
    OUT.mkdir(mode=0o700);h=b.dump(OUT/'result.json',result)
    print('RESULT',h,json.dumps({k:v for k,v in result.items() if k!='raw_hashes'}),flush=True)
if __name__=='__main__':
    sys.path.insert(0,str(c.R/'r28-flex/llama.cpp/gguf-py'));main()
