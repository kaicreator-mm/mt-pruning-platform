"""D02 one retained expert rank-one down-projection feasibility on existing traces. No native model mutation."""
import hashlib,json,sys
import numpy as np
import r33_c01_complement as c
b=c.base
L=(15,)
OUT=c.O/'d02-rank1-retained-v1'
def rank1(Z,R):
    # Exact rank-one ridge optimum in the row-space. Fixed lambda relative
    # to the nonzero Gram trace, never tuned on held states.
    Z=np.asarray(Z,dtype=np.float64);R=np.asarray(R,dtype=np.float64)
    assert Z.ndim==R.ndim==2 and Z.shape[0]==R.shape[0]
    g,U=np.linalg.eigh(Z@Z.T);keep=g>max(1e-12,g[-1]*1e-10)
    assert keep.any();g=g[keep];U=U[:,keep];lam=float(.1*g.mean())
    C=np.sqrt(g/(g+lam))[:,None]*(U.T@R)
    val,W=np.linalg.eigh(C@C.T);q=W[:,-1];s=float(np.sqrt(max(0,val[-1])));assert s>0
    a=Z.T@U@(q/np.sqrt(g*(g+lam)));v=q@C
    return a.astype(np.float32),v.astype(np.float32),lam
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
    assert not picked&{x['id'] for x in q['rows']}
    meta=[];states=[];raw={}
    def read(f,x,split,h,verdict=None):
        assert b.sha(f)==h;raw[str(f.relative_to(c.R))]=h
        z,_=c.trace(f,x,L,c.pos(x))
        for step,v in z:
            meta.append(dict(id=x['id'],direction=x['direction'],split=split,verdict=verdict,step=step));states.append(v)
    for i,x in enumerate(p['rows']):
        if x['split']=='fit' and x['id'] not in picked:continue
        assert x['split'] in ('fit','holdout')
        f=c.A/'fusion'/f'{i}-1.bin';read(f,x,'fit' if x['split']=='fit' else 'dev',comp['files'][str(f.relative_to(c.D))]['sha256'])
    for i,x in enumerate(q['rows']):
        f=c.N/'fusion'/f'{i}-1.bin';read(f,x,'outcome',n['files'][f'fusion/{i}-1.bin']['sha256'],x['fusion'])
    t={a:{v.name:v for v in gguf.GGUFReader(f).tensors} for a,f in [('fusion',c.FUSION),('teacher',c.TEACHER)]}
    fidx=np.array([i for i,m in enumerate(meta) if m['split']=='fit']);fm=[meta[i] for i in fidx]
    def dq(a,name,i=None):
        v=t[a][name];z=v.data if i is None else v.data[i]
        x=gguf.quants.dequantize(z,v.tensor_type).astype(np.float32,copy=False);assert np.isfinite(x).all();return x
    def features(a,l,i,X):
        g,u=[dq(a,f'blk.{l}.ffn_{tag}_exps.weight',i) for tag in ('gate','up')]
        G=X@g.T;U=X@u.T
        return (G/(1+np.exp(-np.clip(G,-80,80))))*U
    def expert(a,l,i,X):
        return features(a,l,i,X)@dq(a,f'blk.{l}.ffn_down_exps.weight',i).T
    l=15;k=str(l);pre=f'blk.{l}.';X=np.stack([v['ffn_norm-'+k] for v in states]);ids=mask[k];ix={e:i for i,e in enumerate(ids)}
    w=dq('fusion',pre+'ffn_gate_inp.weight');bias=dq('fusion',pre+'exp_probs_b')
    prob=np.zeros((len(X),128),np.float32);score=prob.copy()
    prob[:,ids]=1/(1+np.exp(-np.clip(X@w.T,-80,80)));score[:,ids]=prob[:,ids]+bias
    wt=dq('teacher',pre+'ffn_gate_inp.weight');bt=dq('teacher',pre+'exp_probs_b')
    tp=1/(1+np.exp(-np.clip(X@wt.T,-80,80)));ti,tw=c.route(tp,tp+bt,range(128));target=np.zeros_like(X)
    for e in sorted(set(ti.ravel())):
        j=np.where((ti==e).any(1))[0];target[j]+=expert('teacher',l,int(e),X[j])*(tw[j]*(ti[j]==e)).sum(1)[:,None]
    ri,rw=c.route(prob,score,ids);pred=np.zeros_like(X)
    for j,v in enumerate(states):assert set(ri[j])=={ids[int(e)] for e in v['ffn_moe_topk-'+k]}
    for e in sorted(set(ri.ravel())):
        j=np.where((ri==e).any(1))[0];pred[j]+=expert('fusion',l,ix[e],X[j])*(rw[j]*(ri[j]==e)).sum(1)[:,None]
    bridge=max(float(np.linalg.norm(v['ffn_moe_out-'+k]-pred[j])/max(np.linalg.norm(v['ffn_moe_out-'+k]),1e-30)) for j,v in enumerate(states));assert bridge<=.15
    base=c.errors(target,pred);residual=target-pred
    import collections
    cnt=collections.Counter((m['direction'],m['id']) for m in fm)
    assert collections.Counter(d for d,_ in cnt)=={'zh-my':16,'my-zh':16}
    # Source-balanced normalized L2: one deterministic ridge scale, fixed rank one.
    weight=np.array([1/np.sqrt(cnt[m['direction'],m['id']]) for m in fm])/np.maximum(np.linalg.norm(target[fidx],axis=1),1e-6)
    fitbase=c.source_stats(base[fidx],fm,'fit')
    def gain(err):
        s=c.source_stats(err,fm,'fit')
        return [1-np.mean([v for (d,_),v in s.items() if d==di])/max(1e-30,np.mean([v for (d,_),v in fitbase.items() if d==di])) for di in ('zh-my','my-zh')]
    best=None;eligible=[]
    for e in sorted(set(ri[fidx].ravel())):
        active=(ri[fidx]==e).any(1);support={d:len({m['id'] for m,v in zip(fm,active) if v and m['direction']==d}) for d in ('zh-my','my-zh')}
        if min(support.values())<4:continue
        route=(rw[fidx]*(ri[fidx]==e)).sum(1)
        z=features('fusion',l,ix[e],X[fidx])*route[:,None]
        a,v,lam=rank1(z*weight[:,None],residual[fidx]*weight[:,None])
        correction=(z@a)[:,None]*v[None,:]
        g=gain(c.errors(target[fidx],pred[fidx]+correction))
        eligible.append(dict(expert=int(e),support=support,fit_gain=g))
        key=(min(g),sum(g),-int(e))
        if best is None or key>best[0]:best=(key,int(e),a,v,lam,support,g)
    assert best is not None
    _,e,a,v,lam,support,g=best
    # Fit-only selection completed; evaluate the one frozen candidate.
    route=(rw*(ri==e)).sum(1);z=features('fusion',l,ix[e],X)*route[:,None]
    updated=pred+(z@a)[:,None]*v[None,:];err=c.errors(target,updated)
    dev=c.summary(base,err,meta,'dev');out=c.summary(base,err,meta,'outcome')
    assert set(dev)=={'zh-my','my-zh'} and all(x['n']==16 for x in dev.values())
    assert set(out)=={'my-zh'} and out['my-zh']['n']==20
    outmeta=[dict(m,split='protect' if m['split']=='outcome' and m['verdict']=='P' else 'other') for m in meta]
    protect=c.summary(base,err,outmeta,'protect')
    assert set(protect)=={'my-zh'} and protect['my-zh']['n']>0
    weight0=dq('fusion',pre+'ffn_down_exps.weight',ix[e]);delta_norm=float(np.linalg.norm(a)*np.linalg.norm(v));relative=delta_norm/float(np.linalg.norm(weight0))
    admitted=all(x['relative_gain']>=.01 and x['max_relative_worsening']<=.05 for x in dev.values()) and out['my-zh']['relative_gain']>=.01 and protect['my-zh']['relative_gain']>=0 and protect['my-zh']['max_relative_worsening']<=.05 and relative<=.02
    result=dict(status='ACTUAL_D02_RANK1_RETAINED_FUNCTIONAL_SCREEN',admitted_for_next_step=admitted,layer=l,expert=e,local_slot=ix[e],support=support,fit_gain=g,lambda_ridge=lam,eligible=eligible,positions=len(meta),raw_hashes=raw,bridge_max=bridge,dev=dev,outcome=out,protected=protect,relative_down_delta_frobenius=relative,limits='One rank1 down-matrix parameter update approximated in float on actual same-state quantized weights and inputs, fit-only expert selection; no actual GGUF export, no native quality claim. Distinct from I16 output mixing; no masks or routes changed. Historical held cohorts not independent gold.')
    OUT.mkdir(mode=0o700)
    np.savez(OUT/'delta-factors.npz',a=a,v=v,layer=l,expert=e,local_slot=ix[e]);result['factors_sha256']=b.sha(OUT/'delta-factors.npz')
    h=b.dump(OUT/'result.json',result)
    print('RESULT',h,json.dumps({k:v for k,v in result.items() if k not in ('raw_hashes','eligible')},ensure_ascii=False),flush=True)
if __name__=='__main__':
    sys.path.insert(0,str(c.R/'r28-flex/llama.cpp/gguf-py'));main()
