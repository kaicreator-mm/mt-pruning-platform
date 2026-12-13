"""Post-hoc oracle opportunity bound on synthetic task-only top8-of64 swaps.
Not an executable selector, no training, no target weights or real translation data.
"""
import json, statistics as st, torch
SEEDS=(743,751,757,761,769)
REGIMES=('localized','shift','null')
WIDTHS=(1,2,4,8,16,56)
D,E,K,V,R,N=24,64,8,12,4,8192

def run(seed,regime):
    torch.manual_seed(seed)
    w=torch.randn(D,E)/D**.5; bias=torch.randn(E)*.07
    a=torch.randn(D,R)/D**.5; b=torch.randn(R,E)*.65
    expert=torch.randn(E,D,V)/D**.5
    g=torch.Generator().manual_seed(seed*10000+47)
    x=torch.randn(N,D,generator=g);p=(x@w).sigmoid();s=p+bias
    ranked=s.argsort(1,descending=True);ids=ranked[:,:K];weak=ids[:,-1]
    outside=torch.ones_like(p,dtype=torch.bool);outside.scatter_(1,ids,False)
    o=torch.einsum('nd,edv->nev',x,expert)
    weights=p.gather(1,ids);mass=weights.sum(1)
    total=(o.gather(1,ids[:,:,None].expand(-1,-1,V))*weights[:,:,None]).sum(1)
    base=total/mass[:,None]*2.826
    ar=torch.arange(N);old=p[ar,weak];oldo=o[ar,weak]
    swap=(total[:,None,:]-old[:,None,None]*oldo[:,None,:]+p[:,:,None]*o)/(mass[:,None,None]-old[:,None,None]+p[:,:,None])*2.826
    active=x[:,0]+.4*x[:,1]>(.65 if regime=='shift' else 0.)
    if regime=='null':active[:]=False
    corr=(x@a)@b
    if regime=='shift':corr=.8*corr+.1*torch.randn(N,E,generator=g)
    choice=(s+corr).masked_fill(~outside,-torch.inf).argmax(1)
    y=torch.where(active[:,None],swap[ar,choice],base).argmax(1)
    before=base.argmax(1)==y
    base_loss=-base.log_softmax(1)[ar,y]
    correct=swap.argmax(2)==y[:,None]
    loss=-swap.log_softmax(2).gather(2,y[:,None,None].expand(-1,E,1)).squeeze(2)
    rows=[]
    for width in WIDTHS:
        c=ranked[:,K:K+width];hit=correct.gather(1,c).any(1)
        oracle=before|hit
        # CE oracle chooses best task loss among original and shortlist. This can change correct argmax.
        v,j=loss.gather(1,c).min(1);use=v<base_loss
        ce=torch.where(use,correct[ar,c[ar,j]],before)
        rows.append(dict(seed=seed,regime=regime,width=width,n=N,base_correct=int(before.sum()),oracle_correct=int(oracle.sum()),correctable_errors=int((~before&hit).sum()),ce_correct=int(ce.sum()),ce_harm=int((before&~ce).sum()),ce_changes=int(use.sum()),teacher_active=int(active.sum()),teacher_in_shortlist=int((active&(c==choice[:,None]).any(1)).sum())))
    return rows

def main():
    torch.set_num_threads(2)
    rows=[r for s in SEEDS for g in REGIMES for r in run(s,g)]
    agg=[]
    for g in REGIMES:
        all_rows=[r for r in rows if r['regime']==g and r['width']==56]
        denom=sum(r['correctable_errors'] for r in all_rows)
        for k in WIDTHS:
            rr=[r for r in rows if (r['regime'],r['width'])==(g,k)]
            agg.append(dict(regime=g,width=k,base=st.mean(r['base_correct']/N for r in rr),oracle_gain=st.mean(r['correctable_errors']/N for r in rr),oracle_opportunity_fraction=sum(r['correctable_errors'] for r in rr)/denom if denom else None,ce_gain=st.mean((r['ce_correct']-r['base_correct'])/N for r in rr),ce_harm=st.mean(r['ce_harm']/N for r in rr),ce_changes=st.mean(r['ce_changes']/N for r in rr),teacher_coverage=sum(r['teacher_in_shortlist'] for r in rr)/sum(r['teacher_active'] for r in rr) if sum(r['teacher_active'] for r in rr) else None))
    # Screening criterion: 4/56 alternatives cover >=80% of full oracle corrections in both non-null regimes.
    # Even if passing, oracle labels are not available at inference; no actual model promotion.
    passed=all(next(z for z in agg if z['regime']==g and z['width']==4)['oracle_opportunity_fraction']>=.8 for g in ('localized','shift'))
    print(json.dumps(dict(scope='synthetic_posthoc_oracle_not_selector',comparisons=len(rows),optimizer_updates=0,shortlist_screen_pass=passed,aggregate=agg,rows=rows),indent=2))
if __name__=='__main__':main()
