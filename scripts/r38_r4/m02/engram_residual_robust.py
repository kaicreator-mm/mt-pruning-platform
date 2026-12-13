"""Synthetic CPU residual intervention study; no Hy-MT3 weights or project data."""
import json, statistics as st, torch
from torch import nn
from torch.nn import functional as F
SEEDS=(613,617,619,631,641)
REGIMES=('localized','shift','null')
D,V,N,STEPS=24,12,64,100
THRESHOLDS=(0.,.05,.1,.15,.2,.3,.4,.5,.6,.8,1.)
def run(seed,regime):
    torch.manual_seed(seed)
    head=torch.randn(D,V)/D**.5; table=torch.randn(N,D)*.65
    def panel(n,offset,phase):
        g=torch.Generator().manual_seed(seed*10000+offset)
        h=torch.randn(n,D,generator=g); keys=torch.randint(N,(n,),generator=g)
        known=keys<48; m=table[keys]*known[:,None]
        active=known&(h[:,0]+.4*h[:,1]>((.9 if phase=='test' else .65 if phase=='stress' else 0) if regime=='shift' else 0))
        if regime=='null':active[:]=False
        y=((h+active[:,None]*m)@head).argmax(-1)
        b=h@head; candidate=(h+m)@head
        top=b.topk(2,dim=-1).values
        x=torch.cat([F.normalize(h,dim=-1)*D**.5,m,(top[:,0]-top[:,1])[:,None]],1)
        return x,h,m,known,y,b,candidate
    tr=panel(3072,11,'train');cal=panel(4096,29,'cal');stress=panel(4096,39,'stress');te=panel(8192,47,'test')
    def metric(p,z,active):
        _,_,_,known,y,b,_=p;before=b.argmax(-1)==y;after=z.argmax(-1)==y
        return dict(n=len(y),base=int(before.sum()),correct=int(after.sum()),harm=int((before&~after).sum()),fix=int((~before&after).sum()),active=int(active.sum()),unseen_delta=float((after.float()-before.float())[~known].mean()),nll=float(F.cross_entropy(z,y)))
    rows=[]; calibration=[]
    for mode in ('ce_gate','outcome_gate'):
        torch.manual_seed(seed+700)
        model=nn.Sequential(nn.Linear(2*D+1,16),nn.Tanh(),nn.Linear(16,1 if mode=='ce_gate' else 3))
        opt=torch.optim.AdamW(model.parameters(),lr=.015,weight_decay=.005)
        g=torch.Generator().manual_seed(seed*10000+71)
        x,h,m,known,y,b,c=tr
        label=1+(c.argmax(-1)==y).long()-(b.argmax(-1)==y).long()
        for _ in range(STEPS):
            ix=torch.randint(len(y),(128,),generator=g);p=model(x[ix])
            if mode=='ce_gate':
                alpha=p.sigmoid()*known[ix,None];loss=F.cross_entropy(b[ix]+alpha*(c[ix]-b[ix]),y[ix])
            else:loss=F.cross_entropy(p,label[ix])
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            def score(p):
                z=model(p[0]);return z[:,0].sigmoid() if mode=='ce_gate' else (z.softmax(-1)[:,2]-z.softmax(-1)[:,0])
            cs,ss,ts=score(cal),score(stress),score(te)
            # Same hard full-residual candidate for both selectors. Calibration chooses
            # threshold only, not test labels. Include no-intervention threshold.
            opts=[]; robust=[]
            for t in THRESHOLDS:
                a=(cs>t)&cal[3];z=torch.where(a[:,None],cal[6],cal[5]);r=metric(cal,z,a)
                eligible=r['harm']/r['n']<=.0025 and r['active']/r['n']<=.5
                calibration.append(dict(seed=seed,regime=regime,mode=mode,threshold=t,domain='nominal',eligible=eligible,**r))
                if eligible:opts.append((r['correct']-r['base'],-r['active'],t))
                sa=(ss>t)&stress[3];sr=metric(stress,torch.where(sa[:,None],stress[6],stress[5]),sa)
                se=sr['harm']/sr['n']<=.0025 and sr['active']/sr['n']<=.5
                calibration.append(dict(seed=seed,regime=regime,mode=mode,threshold=t,domain='stress',eligible=se,**sr))
                if eligible and se:robust.append((min(r['correct']-r['base'],sr['correct']-sr['base']),-max(r['active'],sr['active']),t))
            t=max(opts)[2] if opts else 1.;a=(ts>t)&te[3]
            z=torch.where(a[:,None],te[6],te[5]);r=metric(te,z,a);r.update(seed=seed,regime=regime,mode=mode,strategy='hard_calibrated',threshold=t);rows.append(r)
            rt=max(robust)[2] if robust else 1.;ra=(ts>rt)&te[3]
            rr=metric(te,torch.where(ra[:,None],te[6],te[5]),ra);rr.update(seed=seed,regime=regime,mode=mode,strategy='hard_robust',threshold=rt);rows.append(rr)
            if mode=='ce_gate':
                alpha=ts*te[3];z=te[5]+alpha[:,None]*(te[6]-te[5]);r=metric(te,z,alpha>0);r.update(seed=seed,regime=regime,mode=mode,strategy='soft',threshold=None);rows.append(r)
            # Match selected count to low base margin among known keys.
            k=int(a.sum());mask=torch.zeros_like(a)
            margin=te[0][:,-1].masked_fill(~te[3],torch.inf)
            if k:mask[margin.argsort()[:k]]=True
            r=metric(te,torch.where(mask[:,None],te[6],te[5]),mask);r.update(seed=seed,regime=regime,mode=mode,strategy='confidence_matched',threshold=None);rows.append(r)
    r=metric(te,te[6],te[3]);r.update(seed=seed,regime=regime,mode='none',strategy='always_known',threshold=None);rows.append(r)
    return rows,calibration

def main():
    torch.set_num_threads(2);rows=[];cal=[]
    for s in SEEDS:
        for r in REGIMES:
            x,c=run(s,r);rows+=x;cal+=c
    agg=[]
    for regime in REGIMES:
        for mode,strategy in [('none','always_known'),('ce_gate','soft'),('ce_gate','hard_calibrated'),('outcome_gate','hard_calibrated'),('ce_gate','hard_robust'),('outcome_gate','hard_robust'),('ce_gate','confidence_matched'),('outcome_gate','confidence_matched')]:
            rr=[r for r in rows if (r['regime'],r['mode'],r['strategy'])==(regime,mode,strategy)]
            agg.append(dict(regime=regime,mode=mode,strategy=strategy,base=st.mean(r['base']/r['n'] for r in rr),gain=st.mean((r['correct']-r['base'])/r['n'] for r in rr),harm=st.mean(r['harm']/r['n'] for r in rr),coverage=st.mean(r['active']/r['n'] for r in rr),wins=sum(r['correct']>r['base'] for r in rr),unseen_delta=st.mean(r['unseen_delta'] for r in rr)))
    get=lambda r,m,s:next(a for a in agg if (a['regime'],a['mode'],a['strategy'])==(r,m,s))
    a=get('localized','outcome_gate','hard_robust');b=get('shift','outcome_gate','hard_robust');c=get('null','outcome_gate','hard_robust')
    # Method screen fixed before run. Need additional gain beyond calibrated CE gate,
    # not merely improvement over obviously harmful unconditional memory.
    passed=all(x['gain']>=.005 and x['wins']>=4 and x['harm']<=.005 and x['unseen_delta']==0 for x in (a,b)) and a['gain']-get('localized','ce_gate','hard_robust')['gain']>=.005 and b['gain']-get('shift','ce_gate','hard_robust')['gain']>=.005 and c['gain']>=-.0025
    print(json.dumps(dict(scope='synthetic_cpu_residual_gate_robust_calibration',fits=30,updates=3000,comparisons=len(rows),calibration_trials=len(cal),screen_eligible=passed,aggregate=agg,rows=rows,calibration=cal),indent=2))
if __name__=='__main__':main()
