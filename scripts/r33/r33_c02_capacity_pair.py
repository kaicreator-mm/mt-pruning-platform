"""C02 bounded same-state capacity allocation screen, no model mutation.
Compare layers 6/15 at 60+60 vs 56+64 or 64+56, other 45 MoE layers fixed.
Equal routed tensor payload bytes, not whole-model uniform or deployment.
Reuse C01 trace and math; selection only on TRAIN fit, held never used for choice.
"""
import hashlib,json,sys
import numpy as np
import r33_c01_complement as c
b=c.base
L=(6,15)
OUT=c.O/'c02-capacity-pair-v2'
def allocation(costs):
    assert set(costs)==set(L) and costs[6]==costs[15]
    return [(60,60),(56,64),(64,56)]
def choose(masks,prob,score,Y,idx,target,meta):
    mask=list(masks); ret={64:(mask.copy(),c.errors(target,c.combine(*c.route(prob,score,mask),Y,idx)))}
    for n in range(63,55,-1):
        best=None
        for e in mask:
            trial=[x for x in mask if x!=e]
            err=c.errors(target,c.combine(*c.route(prob,score,trial),Y,idx))
            s=c.source_stats(err,meta,'fit')
            means=[np.mean([v for (d,_),v in s.items() if d==di]) for di in ('zh-my','my-zh')]
            key=(max(means),sum(means),e)
            if best is None or key<best[0]:best=(key,trial,err)
        _,mask,err=best
        if n in (60,56):ret[n]=(mask.copy(),err)
    return ret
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
    costs={};payload=0
    tags=('ffn_gate_inp.weight','exp_probs_b','ffn_gate_exps.weight','ffn_up_exps.weight','ffn_down_exps.weight')
    for l in range(1,48):
        ts=[t['fusion'][f'blk.{l}.{tag}'] for tag in tags]
        assert all(int(v.shape[-1])==64 and int(v.n_bytes)%64==0 for v in ts)
        costs[l]=sum(int(v.n_bytes)//64 for v in ts);payload+=64*costs[l]
    assert payload==8605413120
    arms=allocation({l:costs[l] for l in L})
    fidx=np.array([i for i,m in enumerate(meta) if m['split']=='fit']);fm=[meta[i] for i in fidx]
    layer={};bridges={};masks={}
    def dq(a,name,i=None):
        v=t[a][name];z=v.data if i is None else v.data[i]
        x=gguf.quants.dequantize(z,v.tensor_type).astype(np.float32,copy=False);assert np.isfinite(x).all();return x
    def expert(a,l,i,X):
        g,u,d=[dq(a,f'blk.{l}.ffn_{tag}_exps.weight',i) for tag in ('gate','up','down')]
        G=X@g.T;U=X@u.T
        return ((G/(1+np.exp(-np.clip(G,-80,80))))*U)@d.T
    for l in L:
        k=str(l);pre=f'blk.{l}.';X=np.stack([v['ffn_norm-'+k] for v in states]);ids=mask[k];ix={e:i for i,e in enumerate(ids)}
        w=dq('fusion',pre+'ffn_gate_inp.weight');bias=dq('fusion',pre+'exp_probs_b')
        prob=np.zeros((len(X),128),np.float32);score=prob.copy()
        prob[:,ids]=1/(1+np.exp(-np.clip(X@w.T,-80,80)));score[:,ids]=prob[:,ids]+bias
        wt=dq('teacher',pre+'ffn_gate_inp.weight');bt=dq('teacher',pre+'exp_probs_b')
        tp=1/(1+np.exp(-np.clip(X@wt.T,-80,80)));ti,tw=c.route(tp,tp+bt,range(128));target=np.zeros_like(X)
        for e in sorted(set(ti.ravel())):
            j=np.where((ti==e).any(1))[0];target[j]+=expert('teacher',l,int(e),X[j])*(tw[j]*(ti[j]==e)).sum(1)[:,None]
        Y=np.stack([expert('fusion',l,i,X) for i in range(64)],axis=1)
        ri,rw=c.route(prob,score,ids);pred=c.combine(ri,rw,Y,ix)
        for j,v in enumerate(states):assert set(ri[j])=={ids[int(e)] for e in v['ffn_moe_topk-'+k]}
        bridge=max(float(np.linalg.norm(v['ffn_moe_out-'+k]-pred[j])/max(np.linalg.norm(v['ffn_moe_out-'+k]),1e-30)) for j,v in enumerate(states));assert bridge<=.15
        bridges[l]=bridge
        fit=choose(ids,prob[fidx],score[fidx],Y[fidx],ix,target[fidx],fm)
        masks[l]={n:v[0] for n,v in fit.items()}
        layer[l]={n:c.errors(target,c.combine(*c.route(prob,score,v[0]),Y,ix)) for n,v in fit.items()}
        print('LAYER',l,'bridge',bridge,'cost',costs[l],flush=True)
    def err(a):return (layer[6][a[0]]+layer[15][a[1]])/2
    def fitkey(a):
        s=c.source_stats(err(a),meta,'fit')
        v=[float(np.mean([x for (d,_),x in s.items() if d==di])) for di in ('zh-my','my-zh')]
        return max(v),sum(v),a
    rag=min(arms[1:],key=fitkey);u=err(arms[0]);r=err(rag);k=err((64,64))
    dev=c.summary(u,r,meta,'dev');vs64=c.summary(k,r,meta,'dev');out=c.summary(k,r,meta,'outcome')
    assert set(dev)==set(vs64)=={'zh-my','my-zh'} and all(v['n']==16 for v in dev.values()) and all(v['n']==16 for v in vs64.values())
    assert set(out)=={'my-zh'} and out['my-zh']['n']==20
    # Conservative rationale for investing in loader work, not deployment admission.
    admitted=all(v['relative_gain']>=.01 and v['max_relative_worsening']<=.05 for v in dev.values()) and all(v['relative_gain']>=-.01 and v['max_relative_worsening']<=.05 for v in vs64.values()) and all(v['relative_gain']>=-.01 and v['max_relative_worsening']<=.05 for v in out.values())
    savings=8*costs[6]
    result=dict(status='ACTUAL_C02_SCOPED_EQUAL_BYTE_FUNCTIONAL_SCREEN',admitted_for_runtime_prototype=admitted,positions=len(meta),raw_hashes=raw,bridges=bridges,per_layer_bytes=costs,full_routed_payload=payload,matched_routed_payload=payload-savings,savings_bytes=savings,uniform_pair=list(arms[0]),ragged_pair=list(rag),fit_objective={str(a):fitkey(a)[:2] for a in arms},dev_vs_equal_pair=dev,dev_vs_k64=vs64,outcome_vs_k64=out,masks=masks,limits='Only pair-local width allocation; other layers fixed K64, mean 3000/47, no new GGUF or full-model uniform control; teacher quantized same-state local proxy, not translation quality. Held historical evidence, no independent gold.')
    OUT.mkdir(mode=0o700);h=b.dump(OUT/'result.json',result)
    print('RESULT',h,json.dumps({k:v for k,v in result.items() if k not in ('raw_hashes','masks','per_layer_bytes')},ensure_ascii=False),flush=True)
if __name__=='__main__':
    sys.path.insert(0,str(c.R/'r28-flex/llama.cpp/gguf-py'));main()
