"""Synthetic CPU count-memory screen, not a Hy-MT3 or translation evaluation."""
import json, numpy as np
SEEDS=(307,311,313,317,331)
REGIMES=('stable','shift','null')
N=64; C=12; V=12; B=384

def run(seed,regime):
    rng=np.random.default_rng(seed); default=rng.integers(V,size=N)
    # Context overrides are sparse and independently generated, not provided to memory.
    override=rng.random((N,C))<.30 if regime!='null' else np.zeros((N,C),bool)
    alt=(default[:,None]+rng.integers(1,V,size=(N,C)))%V
    drift=rng.random((N,C))<.18
    drift_alt=(alt+rng.integers(1,V,size=(N,C)))%V
    seen=rng.random((N,C))>.12
    token_prob=1/(np.arange(N)+8)**.65;token_prob/=token_prob.sum()
    ctx_prob=1/(np.arange(C)+2)**.5;ctx_prob/=ctx_prob.sum()
    # Fixed deterministic bucket map, same for pooled and collision-reject memory.
    address=rng.integers(B,size=N*C)
    def panel(n,offset,phase):
        g=np.random.default_rng(seed*10000+offset)
        t=g.choice(N,n,p=token_prob); c=g.choice(C,n,p=ctx_prob)
        if phase=='train':
            ix=~seen[t,c]
            while ix.any():
                t[ix]=g.choice(N,ix.sum(),p=token_prob);c[ix]=g.choice(C,ix.sum(),p=ctx_prob);ix=~seen[t,c]
        y=np.where(override[t,c],alt[t,c],default[t])
        if regime=='shift' and phase!='train':
            # Independent draws on drifting contexts; test shift stronger than calibration.
            change=override[t,c]&drift[t,c]&(g.random(n)<(.5 if phase=='cal' else .9))
            y=np.where(change,drift_alt[t,c],y)
        # Irreducible label noise; no test labels enter routing.
        noise=g.random(n)<.025;y=np.where(noise,(y+g.integers(1,V,n))%V,y)
        # Imperfect frozen base, noisy contextual predictions, confidence not an oracle.
        base=default[t].copy(); gets=override[t,c]&(g.random(n)<.22)
        base[gets]=alt[t[gets],c[gets]]
        wrong=g.random(n)<.04;base[wrong]=(base[wrong]+g.integers(1,V,wrong.sum()))%V
        return t,c,y,base
    tr=panel(14000,11,'train');cal=panel(6000,29,'cal');te=panel(12000,47,'test')
    uni=np.zeros((N,V),np.int64);pool=np.zeros((B,V),np.int64);tag=np.full(B,-1,np.int64);collision=np.zeros(B,bool)
    t,c,y,_=tr;k=t*C+c;a=address[k]
    np.add.at(uni,(t,y),1);np.add.at(pool,(a,y),1)
    for aa,kk in zip(a,k):
        if tag[aa]<0:tag[aa]=kk
        elif tag[aa]!=kk:collision[aa]=True
    def features(panel):
        t,c,y,base=panel;k=t*C+c;a=address[k]
        def top(count):
            n=count.sum(1);pred=count.argmax(1);conf=count.max(1)/np.maximum(n,1);return pred,n,conf
        u,un,uc=top(uni[t]);h,hn,hc=top(pool[a]);safe=(tag[a]==k)&~collision[a]
        return y,base,u,un,uc,h,hn,hc,safe,seen[t,c]
    def predict(f,method,params=None):
        y,b,u,un,uc,h,hn,hc,safe,known=f
        if method=='base':return b,np.zeros(len(b),bool)
        if method=='unigram':p=np.where(un>0,u,b)
        elif method=='pooled':p=np.where(hn>0,h,b)
        elif method=='exact':p=np.where(safe,h,b)
        else:
            mn,conf,back=params
            use=safe&(hn>=mn)&(hc>=conf)
            # Unigram fallback must satisfy stronger support and confidence.
            p=np.where(use,h,np.where(back&(un>=2*mn)&(uc>=min(.99,conf+.1)),u,b))
        return p,p!=b
    def metrics(f,p,act):
        y,b,*_,known=f;corr=b==y;fix=(~corr)&(p==y);harm=corr&(p!=y)
        return dict(acc=float(np.mean(p==y)),base=float(np.mean(corr)),delta=float(np.mean(fix)-np.mean(harm)),harm=float(np.mean(harm)),fix=float(np.mean(fix)),coverage=float(np.mean(act)),unseen_delta=float(np.mean((p==y)[~known])-np.mean(corr[~known])),unseen_harm=float(np.mean(harm[~known])))
    cf,tf=features(cal),features(te); choices=[]
    for n in (3,8,16,32):
        for conf in (.70,.80,.90,.97):
            for back in (False,True):
                p,a=predict(cf,'select',(n,conf,back));m=metrics(cf,p,a)
                if m['harm']<=.008 and m['unseen_delta']>=-.005:choices.append((m['delta'],-m['coverage'],n,conf,back))
    params=max(choices)[2:] if choices else (10**9,1.,False)
    rows=[]
    for m in ('base','unigram','pooled','exact','select'):
        p,a=predict(tf,m,params);z=metrics(tf,p,a);z.update(seed=seed,regime=regime,method=m,params=params if m=='select' else None,collision_buckets=int(collision.sum()),occupied=int((tag>=0).sum()));rows.append(z)
    return rows

def main():
    rows=[x for s in SEEDS for r in REGIMES for x in run(s,r)]
    agg=[]
    for r in REGIMES:
        for m in ('base','unigram','pooled','exact','select'):
            rr=[x for x in rows if x['regime']==r and x['method']==m]
            agg.append(dict(regime=r,method=m,positive_seeds=sum(x['delta']>0 for x in rr),**{k:float(np.mean([x[k] for x in rr])) for k in ('base','acc','delta','harm','fix','coverage','unseen_delta','unseen_harm','collision_buckets','occupied')}))
    get=lambda r,m:next(x for x in agg if (x['regime'],x['method'])==(r,m))
    s=get('stable','select');shift=get('shift','select');null=get('null','select');e=get('stable','exact')
    # Frozen before execution: significant stable improvement, no damage to unseen or null,
    # useful under drift; vs exact either retain gain (within .5pp) and cut harm >=30%, or improve gain.
    eligible=s['delta']>=.01 and s['positive_seeds']>=4 and s['harm']<=.01 and shift['delta']>0 and shift['harm']<=.01 and min(s['unseen_delta'],shift['unseen_delta'])>=-.005 and null['delta']>=-.0025 and (s['delta']>=e['delta']+.005 or (s['delta']>=e['delta']-.005 and s['harm']<=.7*e['harm']))
    print(json.dumps(dict(scope='synthetic_cpu_count_memory_only',seeds=list(SEEDS),regimes=list(REGIMES),fits=len(SEEDS)*len(REGIMES),comparisons=len(rows),screen_eligible=eligible,aggregate=agg,rows=rows),indent=2))
if __name__=='__main__':main()
