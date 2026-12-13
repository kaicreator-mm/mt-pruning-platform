"""Synthetic CPU top8-of64 swap policy; no Hy-MT3 weights or training data."""
import json, statistics as st, torch
from torch import nn
from torch.nn import functional as F
SEEDS=(709,719,727,733,739)
REGIMES=('localized','shift','null')
D,E,K,V,R,STEPS=24,64,8,12,4,100
THRESHOLDS=(0.,.025,.05,.1,.2,.4,.6,1.,2.,4.,100.)
def run(seed,regime):
    torch.manual_seed(seed)
    w=torch.randn(D,E)/D**.5; bias=torch.randn(E)*.07
    a=torch.randn(D,R)/D**.5; b=torch.randn(R,E)*.65
    expert=torch.randn(E,D,V)/D**.5
    def panel(n,off,phase):
        g=torch.Generator().manual_seed(seed*10000+off)
        x=torch.randn(n,D,generator=g); p=(x@w).sigmoid(); s=p+bias
        ids=s.topk(K,dim=1).indices; weak=ids[:,-1]; outside=torch.ones_like(p,dtype=torch.bool);outside.scatter_(1,ids,False)
        o=torch.einsum('nd,edv->nev',x,expert)
        weights=p.gather(1,ids); mass=weights.sum(1); total=(o.gather(1,ids[:,:,None].expand(-1,-1,V))*weights[:,:,None]).sum(1)
        base=total/mass[:,None]*2.826
        ar=torch.arange(n); old=p[ar,weak]; oldo=o[ar,weak]
        swap=(total[:,None,:]-old[:,None,None]*oldo[:,None,:]+p[:,:,None]*o)/(mass[:,None,None]-old[:,None,None]+p[:,:,None])*2.826
        candidates=torch.cat((base[:,None,:],swap),1)
        mask=torch.cat((torch.ones(n,1,dtype=torch.bool),outside),1)
        active=x[:,0]+.4*x[:,1]>(.65 if regime=='shift' and phase=='test' else 0.)
        if regime=='null':active[:]=False
        corr=(x@a)@b
        if regime=='shift' and phase=='test':corr=.8*corr+.1*torch.randn(n,E,generator=g)
        # Constructed teacher picks one outside expert, with original sigmoid weights.
        # Only task class label is exposed to optimizer, not teacher route or scores.
        choice=(s+corr).masked_fill(~outside,-torch.inf).argmax(1)+1
        y=candidates[ar,torch.where(active,choice,0)].argmax(1)
        correct=candidates.argmax(2)==y[:,None]
        loss=-candidates.log_softmax(2).gather(2,y[:,None,None].expand(-1,E+1,1)).squeeze(2)
        return x,mask,y,correct,loss,active,base
    tr=panel(3072,11,'train');cal=panel(4096,29,'cal');te=panel(8192,47,'test')
    def metric(p,idx):
        x,mask,y,c,loss,active,_=p;before=c[:,0];after=c[torch.arange(len(idx)),idx];delta=after.float()-before.float()
        assert mask[torch.arange(len(idx)),idx].all()
        return dict(n=len(idx),base=int(before.sum()),correct=int(after.sum()),harm=int((before&~after).sum()),fix=int((~before&after).sum()),changed=int((idx!=0).sum()),inactive_delta=float(delta[~active].mean()),nll=float(loss[torch.arange(len(idx)),idx].mean()))
    rows=[];calibration=[]
    for mode in ('task_ce','retention_ce'):
        torch.manual_seed(seed+800)
        net=nn.Sequential(nn.Linear(D,32),nn.Tanh(),nn.Linear(32,E+1));opt=torch.optim.AdamW(net.parameters(),lr=.015,weight_decay=.005)
        g=torch.Generator().manual_seed(seed*10000+71)
        for _ in range(STEPS):
            ix=torch.randint(len(tr[0]),(128,),generator=g);x,mask,y,c,loss,active,_=(z[ix] for z in tr)
            logits=net(x).masked_fill(~mask,-torch.inf);prob=logits.softmax(1)
            cost=loss-loss[:,0:1]
            if mode=='retention_ce':cost=cost+2.*(c[:,0:1]&~c).float()+.05*(torch.arange(E+1)>0)
            objective=(prob*cost).sum(1).mean()
            opt.zero_grad();objective.backward();opt.step()
        with torch.no_grad():
            def scores(p):
                logits=net(p[0]).masked_fill(~p[1],-torch.inf);val,idx=logits[:,1:].max(1);return val-logits[:,0],idx+1
            cs,ci=scores(cal);ts,ti=scores(te);opts=[]
            for q in THRESHOLDS:
                z=metric(cal,torch.where(cs>q,ci,0));ok=z['harm']/z['n']<=.005 and z['changed']/z['n']<=.5
                calibration.append(dict(seed=seed,regime=regime,mode=mode,threshold=q,eligible=ok,**z))
                if ok:opts.append((z['correct']-z['base'],-z['changed'],q))
            q=max(opts)[2] if opts else 100.
            for strategy,idx in [('uncalibrated',torch.where(ts>0,ti,0)),('calibrated',torch.where(ts>q,ti,0))]:
                z=metric(te,idx);rows.append(dict(seed=seed,regime=regime,mode=mode,strategy=strategy,threshold=q if strategy=='calibrated' else 0.,**z))
            # Match exact intervention count; use original ninth-ranked expert as the replacement.
            count=int((ts>q).sum()); x=te[0];s=(x@w).sigmoid()+bias; ids=s.topk(K+1,dim=1).indices
            mask=torch.zeros(len(x),dtype=torch.bool);gap=s.gather(1,ids)[:,-2]-s.gather(1,ids)[:,-1]
            if count:mask[gap.argsort()[:count]]=True
            z=metric(te,torch.where(mask,ids[:,-1]+1,0));rows.append(dict(seed=seed,regime=regime,mode=mode,strategy='ninth_matched',threshold=None,**z))
    return rows,calibration

def main():
    torch.set_num_threads(2); rows=[];cal=[]
    for seed in SEEDS:
        for regime in REGIMES:
            a,b=run(seed,regime);rows+=a;cal+=b
    agg=[]
    for regime in REGIMES:
        for mode in ('task_ce','retention_ce'):
            for strategy in ('uncalibrated','calibrated','ninth_matched'):
                rr=[x for x in rows if (x['regime'],x['mode'],x['strategy'])==(regime,mode,strategy)]
                agg.append(dict(regime=regime,mode=mode,strategy=strategy,base=st.mean(x['base']/x['n'] for x in rr),gain=st.mean((x['correct']-x['base'])/x['n'] for x in rr),harm=st.mean(x['harm']/x['n'] for x in rr),coverage=st.mean(x['changed']/x['n'] for x in rr),inactive_delta=st.mean(x['inactive_delta'] for x in rr),wins=sum(x['correct']>x['base'] for x in rr)))
    get=lambda r,m,s:next(x for x in agg if (x['regime'],x['mode'],x['strategy'])==(r,m,s))
    # Frozen before execution: localized >=1pp, shift >=.5pp, both >=4/5 wins,
    # harm<=1pp, inactive loss<=1pp, null loss<=.25pp, localized >=.5pp over task CE.
    a=get('localized','retention_ce','calibrated');b=get('shift','retention_ce','calibrated');c=get('null','retention_ce','calibrated')
    passed=a['gain']>=.01 and b['gain']>=.005 and min(a['wins'],b['wins'])>=4 and max(a['harm'],b['harm'])<=.01 and min(a['inactive_delta'],b['inactive_delta'])>=-.01 and c['gain']>=-.0025 and a['gain']>=get('localized','task_ce','calibrated')['gain']+.005
    print(json.dumps(dict(scope='synthetic_cpu_task_loss_single_swap',fits=30,updates=3000,comparisons=len(rows),calibration_trials=len(cal),screen_eligible=passed,aggregate=agg,rows=rows,calibration=cal),indent=2))
if __name__=='__main__':main()
