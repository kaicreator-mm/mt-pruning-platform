"""Synthetic CPU representation screen, not Burmese language or Hy-MT3 evidence."""
import json,collections as C,numpy as np
SEEDS=(557,563,569,571,577); REGIMES=('stable','context_shift','null')
CAP=192; N=96; V=12; MODES=('token2','byte6','char2','hybrid')
def run(seed,regime):
    rng=np.random.default_rng(seed); default=rng.integers(V,size=N); alt=(default+rng.integers(1,V,size=N))%V
    affected=rng.random(N)<.35; affected[:]=False if regime=='null' else affected
    if regime=='null': affected[:]=False
    # Artificial strings of fixed-width Unicode code points. Not words or real tokenizer.
    stems=[chr(0x1000+i//12)+chr(0x1010+i%12) for i in range(N)]
    keys={}
    for p in range(16):
        for s in range(N):
            word=chr(0x1020+p)+stems[s]
            token=(('compound',word),) if p%2==0 else (('prefix',p),('stem',s))
            keys[p,s]={'token2':token[-2:],'byte6':word.encode('utf8')[-6:],'char2':word[-2:]}
    def panel(n,off,phase):
        g=np.random.default_rng(seed*10000+off); p=g.integers(0 if phase=='train' else 4,8 if phase=='train' else 16,size=n); s=g.integers(N,size=n)
        # Stable case: label correction shared across prefix forms. Shift: context-dependent label.
        change=affected[s].copy()
        if regime=='context_shift': change &= (p%4 != (0 if phase=='train' else 1 if phase=='cal' else 2))
        y=np.where(change,alt[s],default[s]); noise=g.random(n)<.02; y=np.where(noise,(y+g.integers(1,V,size=n))%V,y)
        base=default[s].copy(); fix=change&(g.random(n)<.20);base[fix]=alt[s[fix]]; err=g.random(n)<.04;base[err]=(base[err]+g.integers(1,V,err.sum()))%V
        return p,s,y,base
    tr=panel(10000,11,'train'); cal=panel(5000,29,'cal'); te=panel(10000,47,'test')
    def build(mode,cap):
        counts={}
        for p,s,y in zip(*tr[:3]):
            k=keys[p,s][mode];counts.setdefault(k,np.zeros(V,dtype=int))[y]+=1
        # exact tags, fixed payload count, global top support (no hash collision confound)
        top=sorted(counts,key=lambda k:(-sum(counts[k]),repr(k)))[:cap]
        return {k:(int(counts[k].argmax()),int(sum(counts[k])),float(max(counts[k])/sum(counts[k]))) for k in top}
    def arrays(panel,mode,table):
        p,s,y,b=panel; out=np.array([table.get(keys[a,c][mode],(-1,0,0.)) for a,c in zip(p,s)])
        return out[:,0].astype(int),out[:,1],out[:,2]
    def metric(panel,pred):
        p,s,y,b=panel; before=b==y; after=pred==y; unseen=p>=8
        return dict(base=int(before.sum()),correct=int(after.sum()),harm=int((before&~after).sum()),fix=int((~before&after).sum()),changed=int((pred!=b).sum()),unseen_n=int(unseen.sum()),unseen_delta=float((after[unseen].astype(float)-before[unseen]).mean()))
    rows=[]
    for mode in MODES:
        modes=('token2','byte6') if mode=='hybrid' else (mode,); tables=[build(m,CAP//len(modes)) for m in modes]
        def prepare(panel):return [arrays(panel,m,t) for m,t in zip(modes,tables)]
        cf,tf=prepare(cal),prepare(te)
        def pred(panel,arr,support,conf):
            out=panel[3].copy(); chosen=np.zeros(len(out),bool)
            for y,n,c in arr:
                use=~chosen&(n>=support)&(c>=conf);out[use]=y[use];chosen|=use
            return out
        options=[]
        for n in (1,4,16,32):
            for c in (.5,.65,.8,.9,.97):
                z=metric(cal,pred(cal,cf,n,c))
                if z['harm']<=50:options.append((z['correct'],-z['changed'],n,c))
        _,_,n,c=max(options) if options else (0,0,10**9,1.)
        z=metric(te,pred(te,tf,n,c));z.update(seed=seed,regime=regime,mode=mode,support=n,confidence=c,used_slots=sum(len(t) for t in tables));rows.append(z)
    return rows

def main():
    rows=[z for s in SEEDS for r in REGIMES for z in run(s,r)];agg=[]
    for r in REGIMES:
        for m in MODES:
            rr=[z for z in rows if z['regime']==r and z['mode']==m]
            agg.append(dict(regime=r,mode=m,base=float(np.mean([z['base']/100 for z in rr])),gain=float(np.mean([(z['correct']-z['base'])/100 for z in rr])),harm=float(np.mean([z['harm']/100 for z in rr])),unseen_gain=float(np.mean([z['unseen_delta']*100 for z in rr])),wins=sum(z['correct']>z['base'] for z in rr),slots=float(np.mean([z['used_slots'] for z in rr]))))
    get=lambda r,m:next(z for z in agg if (z['regime'],z['mode'])==(r,m))
    b=get('stable','byte6');s=get('context_shift','byte6');n=get('null','byte6')
    # Before evaluation: stable >=1pp beyond token2, >=4/5 positive, shifted positive,
    # harm<=1.5pp in both, no null loss >.25pp. Character control distinguishes representation from bytes.
    eligible=b['gain']-get('stable','token2')['gain']>=1 and b['wins']>=4 and s['gain']>0 and max(b['harm'],s['harm'])<=1.5 and n['gain']>=-.25
    print(json.dumps(dict(scope='synthetic_cpu_representation_only',fits=15,comparisons=len(rows),screen_eligible=eligible,aggregate=agg,rows=rows),indent=2))
if __name__=='__main__':main()
