"""One frozen CPU rank4 state-conditioned vs recurrent-feature adapter screen.
Historical holdout is falsification only. No native model modification.
See wave17-loop-trained-adapter-entry.md. No GPU admission.
"""
import hashlib,json,sys
import numpy as np
import r33_c01_complement as c
from r33_loop_budget_core import proxy_gate
from r33_loop_replay_contract import read_trace, route_weight_bridge
b=c.base
L=(18,)
OUT=c.O/'loop-adapter-feature-probe-v1'

def rr_fit(x,y,target,fit,meta):
    # Equal source/direction mass (64 sources per dir, 3 positions per source).
    assert len(fit)==384 and len({(meta[i]['direction'],meta[i]['id']) for i in fit})==128
    xx=x[fit].astype(np.float64); yy=y[fit].astype(np.float64)
    w=1/np.maximum(np.linalg.norm(target[fit].astype(np.float64),axis=1),1e-12)**2
    w=w/w.mean()
    X=xx*np.sqrt(w)[:,None];Y=yy*np.sqrt(w)[:,None]
    eig,U=np.linalg.eigh(X@X.T)
    ok=eig>max(eig.max()*1e-10,1e-12);assert ok.sum()>=4
    eig=eig[ok];U=U[:,ok];lam=.1*eig.mean()
    C=(np.sqrt(eig/(eig+lam))[:,None])*(U.T@Y)
    u,sv,v=np.linalg.svd(C,full_matrices=False)
    A=(X.T@U)@(u[:,:4]/np.sqrt(eig*(eig+lam))[:,None])
    B=sv[:4,None]*v[:4]
    assert A.shape==(2048,4) and B.shape==(4,2048) and np.isfinite(A).all() and np.isfinite(B).all()
    # Reduced-rank ridge objective checked vs no update on fit only.
    obj=float(np.sum((X@A@B-Y)**2)+lam*np.sum((A@B)**2))
    zero=float(np.sum(Y**2));assert obj<=zero+1e-8*zero
    return A.astype(np.float32),B.astype(np.float32),dict(lambda_=float(lam),rank=4,fit_objective=obj,zero_objective=zero)

def correction(x,base,A,B):
    d=(x@A)@B
    assert np.isfinite(d).all()
    mag=np.linalg.norm(d,axis=1,keepdims=True)
    lim=.1*np.linalg.norm(base,axis=1,keepdims=True)
    d=d*np.minimum(1,lim/np.maximum(mag,1e-30))
    return d

def main():
    import gguf
    p=b.js(c.A/'plan.json',b.PINS['plan']); comp=b.js(c.A/'capture-complete.json',b.PINS['capture'])
    q=b.js(c.N/'plan.json','47c18f66539ce66b1aefe7b0d6e5dd3abbbd57717112b8bada9a3b15fdb000a0')
    n=b.js(c.N/'capture-complete.json','fc39d98b1e0749dfb56d7c1e44f3c7c4472b1205c4ee07d8da8f5e9d2aad45d2')
    assert n['plan_sha256']==b.sha(c.N/'plan.json')
    for f,h in ((c.FUSION,c.FH),(c.TEACHER,c.TH)):assert b.sha(f)==h
    mask=c.load_mask(c.R/'r28-mask-design/out/mask-robust64.json',b.PINS['mask'])
    assert len(p['rows'])==160 and len(q['rows'])==20
    assert len({x['id'] for x in p['rows']})==160 and len({x['id'] for x in q['rows']})==20
    assert sum(x['fusion']=='P' for x in q['rows'])==8
    assert not {x['id'] for x in p['rows']}&{x['id'] for x in q['rows']}
    meta=[];states=[];raw={}
    def read(f,x,split,h,verdict=None):
        assert b.sha(f)==h;raw[str(f.relative_to(c.R))]=h
        z,_=read_trace(f,x,L,c.pos(x))
        for step,v in z:
            meta.append(dict(id=x['id'],direction=x['direction'],split=split,verdict=verdict,step=step));states.append(v)
    for i,x in enumerate(p['rows']):
        assert x['split'] in ('fit','holdout')
        f=c.A/'fusion'/f'{i}-1.bin';read(f,x,'fit' if x['split']=='fit' else 'dev',comp['files'][str(f.relative_to(c.D))]['sha256'])
    for i,x in enumerate(q['rows']):
        f=c.N/'fusion'/f'{i}-1.bin';read(f,x,'outcome',n['files'][f'fusion/{i}-1.bin']['sha256'],x['fusion'])
    assert len(raw)==180 and len(meta)==len(states)==540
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
    ci=np.stack([v['ffn_moe_topk-'+k] for v in states]);cw=np.stack([v['ffn_moe_weights_scaled-'+k] for v in states])
    weight_bridge=route_weight_bridge(ids,w,ci,cw)
    y8=routed('fusion',X,ids,w);s0=shared('fusion',X)
    bridge=rel(obs,y8);assert float(bridge.max())<=.15
    # Residual inferred from captured layer output and observed MoE plus reconstructed shared MLP.
    # Verify its normalized state before any counterfactual; not an exact original residual capture.
    h0=end-obs-s0;normw=dq('fusion',pre+'ffn_norm.weight')
    def norm(h):return h/np.sqrt(np.mean(h*h,axis=1,keepdims=True)+1e-5)*normw
    nerr=rel(X,norm(h0));assert float(nerr.max())<=.02,('residual reconstruction',float(nerr.max()))
    ti,tw=route('teacher',X,8);target=routed('teacher',X,ti,tw)+shared('teacher',X)
    base8=y8+s0
    assert np.isfinite(target).all() and np.isfinite(base8).all()
    fit=np.array([i for i,m in enumerate(meta) if m['split']=='fit'])
    assert len(fit)==384
    for d in ('zh-my','my-zh'):
        assert len({meta[i]['id'] for i in fit if meta[i]['direction']==d})==64
    x1=norm(h0+base8)
    f1=routed('fusion',x1,ids,w)+shared('fusion',x1)
    def unit(x):return x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-5)
    feats={'single':unit(x1),'loop':unit(f1)}
    err={'top8':rel(target,base8)};factors={};fits={}
    for arm,x in feats.items():
        A,B,info=rr_fit(x,target-base8,target,fit,meta)
        assert np.array_equal(base8,base8+correction(x,base8,A,np.zeros_like(B)))
        delta=correction(x,base8,A,B)
        frac=np.linalg.norm(delta,axis=1)/np.maximum(np.linalg.norm(base8,axis=1),1e-30)
        assert np.isfinite(frac).all() and float(frac.max())<=.100001
        err[arm]=rel(target,base8+delta);factors[arm+'_A']=A;factors[arm+'_B']=B
        fits[arm]=dict(info,max_relative_correction=float(frac.max()),zero_init_identity=True,parameters=A.size+B.size)
    pm=[dict(m,split='protect' if m['split']=='outcome' and m['verdict']=='P' else 'other') for m in meta]
    summary={arm:{sp:c.summary(err['top8'],err[arm],meta,sp) for sp in ('fit','dev','outcome')} for arm in feats}
    protect={arm:c.summary(err['top8'],err[arm],pm,'protect') for arm in feats}
    comp={sp:c.summary(err['single'],err['loop'],meta,sp) for sp in ('fit','dev','outcome')}
    cp=c.summary(err['single'],err['loop'],pm,'protect')
    single_pass=proxy_gate(summary['single']['dev'],protect['single'])
    loop_pass=proxy_gate(summary['loop']['dev'],protect['loop'])
    incremental=all(v['relative_gain']>=.01 and v['max_relative_worsening']<=.05 for v in comp['dev'].values()) and cp['my-zh']['max_relative_worsening']<=.05
    rows=[dict(m,errors={a:float(e[i]) for a,e in err.items()}) for i,m in enumerate(meta)]
    OUT.mkdir(mode=0o700)
    np.savez(OUT/'factors.npz',**factors)
    result=dict(status='ACTUAL_IDENTITY_ANCHORED_RECURRENT_FEATURE_RANK4_SCREEN',raw_hashes=raw,positions=len(meta),layer=18,route_weight_relative_max=weight_bridge,bridge_max=float(bridge.max()),inferred_norm_relative_max=float(nerr.max()),fit=fits,summary_vs_top8=summary,protected_vs_top8=protect,loop_vs_single=comp,protected_loop_vs_single=cp,single_local_gate_passed=single_pass,loop_local_gate_passed=loop_pass,incremental_gate_passed=bool(incremental),conditional_research_followup=bool(loop_pass and incremental),admitted_for_gpu=False,nominal_calls={'single':{'routed':8,'shared':1,'router':1,'norm':2},'loop':{'routed':16,'shared':2,'router':1,'norm':2}},factors_sha256=b.sha(OUT/'factors.npz'),position_errors=rows,limits='Historical fit128/dev32/outcome20. Fixed rank4 local same-state teacher gap regression, not native recurrent training. Both zero-init outputs equal base in local array math; no native token parity or deployment. Extra recurrence evaluation, no latency/quality/size claim. Positive historical screen requires new prospective source groups before any further admission.')
    h=b.dump(OUT/'result.json',result)
    print('RESULT',h,json.dumps({k:v for k,v in result.items() if k not in ('raw_hashes','position_errors')}),flush=True)
if __name__=='__main__':
    sys.path.insert(0,str(c.R/'r28-flex/llama.cpp/gguf-py'));main()
