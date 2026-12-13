"""CPU-only selective recurrence screen. No real model/data. Constructed regimes.
Calibrate abstention threshold on separate synthetic data, report matched controls.
"""
import json, statistics as st, torch
from torch.nn import functional as F
SEEDS=(239,241,251,257,263)
REGIMES=('recurrent','parallel','mixed_shift')
STEPS=120

def run(seed,regime):
    torch.manual_seed(seed); d,v=24,12
    w=torch.randn(d,d)/d**.5; w2=torch.randn(d,d)/d**.5; head=torch.randn(d,v)/d**.5
    def visit(x):return x+.7*torch.tanh(torch.tanh(x@w)@w2)
    def panel(n,offset,shift=False):
        g=torch.Generator().manual_seed(seed*10000+offset)
        h=torch.randn(n,d,generator=g);u=visit(h);r=visit(u);p=visit(h+.125*torch.tanh(h))
        active=h[:,0]+.35*h[:,1]>0
        if regime=='recurrent': target=r
        elif regime=='parallel':target=p
        else:
            # Not identical to either candidate, and test-only shift in mixture.
            target=torch.where((h[:,2]>(.5 if shift else 0))[:,None],.8*r+.2*p,.2*r+.8*p)
            target=target+.04*torch.randn(n,d,generator=g)
        y=(torch.where(active[:,None],target,u)@head).argmax(-1)
        base=u@head; a=base.topk(2,dim=-1).values
        feats=torch.cat([F.normalize(u,dim=-1)*d**.5,(a[:,0]-a[:,1])[:,None]],dim=-1)
        return feats,y,active,base.argmax(-1),(r@head).argmax(-1),(p@head).argmax(-1)
    tr=panel(3072,11); cal=panel(4096,29); te=panel(8192,47,True)
    def score_metrics(x,selected,cand):
        _,y,active,b,_,_=x; pred=torch.where(selected,cand,b)
        corr=b==y; fix=(~corr)&(pred==y); harm=corr&(pred!=y)
        return dict(acc=float((pred==y).float().mean()),base=float(corr.float().mean()),coverage=float(selected.float().mean()),gain=float(fix.float().mean()),harm=float(harm.float().mean()),inactive_delta=float(((pred==y).float()-(b==y).float())[~active].mean()))
    rows=[]
    for mode,col in [('LOOP',4),('PARALLEL',5)]:
        # Three-way outcome (harm, neutral, fix) from training labels only.
        x,y,_,b,*_=tr;c=tr[col]; label=1+(c==y).long()-(b==y).long()
        torch.manual_seed(seed+900); model=torch.nn.Sequential(torch.nn.Linear(d+1,16),torch.nn.Tanh(),torch.nn.Linear(16,3))
        opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.005)
        g=torch.Generator().manual_seed(seed*10000+71)
        for _ in range(STEPS):
            ix=torch.randint(len(x),(128,),generator=g);loss=F.cross_entropy(model(x[ix]),label[ix]);opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            def score(x):
                p=model(x[0]).softmax(-1);return p[:,2]-p[:,0]
            cs,ts=score(cal),score(te)
            # Fixed candidate thresholds; choose largest calibration gain subject to <=0.25pp harm and <=50% coverage.
            options=[]
            for q in (0.,.025,.05,.075,.1,.15,.2,.3,.4,.5,1.):
                z=score_metrics(cal,cs>q,cal[col]);
                if z['harm']<=.0025 and z['coverage']<=.5:options.append((z['acc']-z['base'],-z['coverage'],q))
            th=max(options)[2] if options else 1.
            sel=ts>th; n=int(sel.sum())
            # Match intervention count to learned selector, with confidence and random ordering.
            conf=te[0][:,-1]; confidence=torch.zeros_like(sel); random=torch.zeros_like(sel)
            if n:
                confidence[conf.argsort()[:n]]=True
                rg=torch.Generator().manual_seed(seed+177);random[torch.randperm(len(sel),generator=rg)[:n]]=True
            for strategy,mask in [('always',torch.ones_like(sel)),('learned',sel),('confidence',confidence),('random',random)]:
                z=score_metrics(te,mask,te[col]);z.update(seed=seed,regime=regime,mode=mode,strategy=strategy,threshold=th if strategy=='learned' else None,delta=z['acc']-z['base']);rows.append(z)
    return rows

def main():
    torch.set_num_threads(2)
    rows=[z for s in SEEDS for r in REGIMES for z in run(s,r)]
    agg=[]
    for r in REGIMES:
        for m in ('LOOP','PARALLEL'):
            for s in ('always','learned','confidence','random'):
                rr=[z for z in rows if (z['regime'],z['mode'],z['strategy'])==(r,m,s)]
                agg.append(dict(regime=r,mode=m,strategy=s,positive_seeds=sum(z['delta']>0 for z in rr),**{k:st.mean(z[k] for z in rr) for k in ('base','acc','delta','coverage','gain','harm','inactive_delta')}))
    # CPU screen only: >=1pp gain over base and matched parallel learned, >=4/5 wins;
    # <=0.5pp total harm, <=1pp inactive degradation, positive mixed-shift gain;
    # parallel-control regime cannot lose >0.5pp overall.
    get=lambda r,m,s:next(z for z in agg if (z['regime'],z['mode'],z['strategy'])==(r,m,s))
    r=get('recurrent','LOOP','learned');p=get('recurrent','PARALLEL','learned');mix=get('mixed_shift','LOOP','learned');neg=get('parallel','LOOP','learned')
    eligible=r['delta']>=.01 and r['delta']-p['delta']>=.01 and r['positive_seeds']>=4 and r['harm']<=.005 and r['inactive_delta']>=-.01 and mix['delta']>0 and mix['harm']<=.005 and neg['delta']>=-.005
    print(json.dumps(dict(scope='synthetic_cpu_previsit_selection',trained_gates=len(SEEDS)*len(REGIMES)*2,updates=len(SEEDS)*len(REGIMES)*2*STEPS,eligible=eligible,aggregate=agg,rows=rows),indent=2))
if __name__=='__main__':main()
