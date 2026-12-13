"""Synthetic CPU fixed-slot exact-tag memory retention screen; no real translation."""
import json, numpy as np
SEEDS=(337,347,349,353,359)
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
    t,c,y,_=tr;k=t*C+c
    key_counts=np.zeros((N*C,V),np.int64);np.add.at(key_counts,(k,y),1)
    totals=key_counts.sum(1); observed=np.flatnonzero(totals)
    # Equal 384 payload/tag slots for all arms. Build-time counts are discarded
    # from the deployment representation; only exact-tag matches are served.
    def build(ways,policy):
        sets=B//ways;tag=np.full((sets,ways),-1,np.int64);counts=np.zeros((sets,ways,V),np.int64)
        for a in range(sets):
            keys=observed[address[observed]%sets==a]
            if policy=='reject' and len(keys)>1:continue
            keys=sorted(keys,key=lambda k:(-totals[k],int(k)))[:ways]
            for j,k in enumerate(keys):tag[a,j]=k;counts[a,j]=key_counts[k]
        return tag,counts
    def features(panel,table):
        t,c,y,base=panel;k=t*C+c;tag,counts=table;sets,ways=tag.shape;a=address[k]%sets
        match=tag[a]==k[:,None];hit=match.any(1);idx=match.argmax(1);cnt=counts[a,idx]
        support=cnt.sum(1);pred=cnt.argmax(1);conf=cnt.max(1)/np.maximum(support,1)
        return y,base,pred,support,conf,hit,seen[t,c]
    def metric(f,n,threshold):
        y,b,p,s,c,hit,known=f;use=hit&(s>=n)&(c>=threshold);out=np.where(use,p,b);correct=b==y;fix=(~correct)&(out==y);harm=correct&(out!=y)
        return dict(acc=float(np.mean(out==y)),base=float(np.mean(correct)),delta=float(np.mean(fix)-np.mean(harm)),harm=float(np.mean(harm)),fix=float(np.mean(fix)),coverage=float(np.mean(out!=b)),hit_rate=float(np.mean(hit)),unseen_delta=float(np.mean((out==y)[~known])-np.mean(correct[~known])),unseen_harm=float(np.mean(harm[~known])))
    rows=[]
    for name,ways,policy in [('reject',1,'reject'),('top1',1,'retain'),('top2',2,'retain'),('top4',4,'retain')]:
        table=build(ways,policy);cf,tf=features(cal,table),features(te,table)
        choices=[]
        for n in (1,3,8,16,32):
            for conf in (.5,.7,.8,.9,.97):
                z=metric(cf,n,conf)
                if z['harm']<=.005:choices.append((z['delta'],-z['coverage'],n,conf))
        n,conf=max(choices)[2:] if choices else (10**9,1.)
        m=metric(tf,n,conf);m.update(seed=seed,regime=regime,method=name,params=[n,conf],slots=B,occupied=int((table[0]>=0).sum()),ways=ways);rows.append(m)
    return rows

def main():
    rows=[x for s in SEEDS for r in REGIMES for x in run(s,r)]
    agg=[]
    for r in REGIMES:
        for m in ('reject','top1','top2','top4'):
            rr=[x for x in rows if x['regime']==r and x['method']==m];base={x['seed']:x for x in rows if x['regime']==r and x['method']=='reject'}
            agg.append(dict(regime=r,method=m,wins_vs_reject=sum(x['acc']>base[x['seed']]['acc'] for x in rr),**{k:float(np.mean([x[k] for x in rr])) for k in ('base','acc','delta','harm','fix','coverage','hit_rate','unseen_delta','unseen_harm','occupied')}))
    get=lambda r,m:next(x for x in agg if (x['regime'],x['method'])==(r,m))
    # Primary candidate top2 frozen before execution. Other arms are diagnostics.
    s=get('stable','top2');shift=get('shift','top2');null=get('null','top2')
    eligible=s['delta']-get('stable','reject')['delta']>=.01 and s['wins_vs_reject']>=4 and s['harm']<=.01 and shift['delta']-get('shift','reject')['delta']>=.005 and shift['harm']<=.01 and min(s['unseen_delta'],shift['unseen_delta'])>=-.005 and null['delta']>=-.0025
    print(json.dumps(dict(scope='synthetic_cpu_fixed_slot_tagged_memory_only',seeds=list(SEEDS),regimes=list(REGIMES),fits=len(SEEDS)*len(REGIMES),comparisons=len(rows),screen_eligible=eligible,aggregate=agg,rows=rows),indent=2))
if __name__=='__main__':main()
