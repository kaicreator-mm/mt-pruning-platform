"""Synthetic CPU method pilot; no corpus, fit binding, Hy-MT3 weights or quality claims."""
import json, statistics, torch
import torch.nn.functional as F

def run(seed, length, weight, steps=80):
    torch.manual_seed(seed)
    d,v,rank=16,12,4
    teacher=torch.randn(d,v)/d**.5
    base=teacher+torch.randn(d,v)*.65
    def panel(n, offset):
        g=torch.Generator().manual_seed(seed*10000+offset)
        x=torch.randn(n,length,d,generator=g)
        truth=(x@teacher).argmax(-1)
        b=torch.randint(length,(n,),generator=g)
        rows=torch.arange(n)
        wrong_logits=(x@base)[rows,b].clone()
        wrong_logits.scatter_(1,truth[rows,b,None],-torch.inf)
        wrong=wrong_logits.argmax(-1)
        return x,truth,b,wrong
    train=panel(192,11);probe=panel(256,29)
    a=torch.nn.Parameter(torch.randn(d,rank)*.1);c=torch.nn.Parameter(torch.zeros(rank,v))
    opt=torch.optim.AdamW([a,c],lr=.025,weight_decay=0.)
    g=torch.Generator().manual_seed(seed*10000+71)
    for _ in range(steps):
        ix=torch.randint(192,(16,),generator=g)
        x,y,b,w=(z[ix] for z in train);rows=torch.arange(len(ix))
        logits=x@base+(x@a)@c
        z=logits[rows,b];good=y[rows,b]
        ce=F.cross_entropy(logits.reshape(-1,v),y.reshape(-1))
        pair=F.softplus(z[rows,w]-z[rows,good]).mean()
        loss=ce+weight*pair
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():
        x,y,b,w=probe;rows=torch.arange(len(y));logits=x@base+(x@a)@c
        pred=logits.argmax(-1);z=logits[rows,b];good=y[rows,b]
        margin=z[rows,good]-z[rows,w];mask=torch.ones_like(y,dtype=torch.bool);mask[rows,b]=False
        return dict(seed=seed,length=length,weight=weight,steps=steps,boundary_accuracy=float((pred[rows,b]==good).float().mean()),ordinary_accuracy=float((pred[mask]==y[mask]).float().mean()),pair_win=float((margin>0).float().mean()),margin=float(margin.mean()),ce=float(F.cross_entropy(logits.reshape(-1,v),y.reshape(-1))))

def main():
    torch.set_num_threads(2)
    rows=[run(seed,length,w) for length in (8,32,96) for seed in (11,23,37,53,71) for w in (0.,.05,.25,.5)]
    agg=[]
    for length in (8,32,96):
        b={r['seed']:r for r in rows if r['length']==length and r['weight']==0}
        for w in (0.,.05,.25,.5):
            rr=[r for r in rows if r['length']==length and r['weight']==w]
            z={k:statistics.mean(r[k] for r in rr) for k in ('boundary_accuracy','ordinary_accuracy','pair_win','margin','ce')}
            z.update(length=length,weight=w,boundary_delta=statistics.mean(r['boundary_accuracy']-b[r['seed']]['boundary_accuracy'] for r in rr),ordinary_delta=statistics.mean(r['ordinary_accuracy']-b[r['seed']]['ordinary_accuracy'] for r in rr),boundary_win_seeds=sum(r['boundary_accuracy']>b[r['seed']]['boundary_accuracy'] for r in rr),pair_delta=statistics.mean(r['pair_win']-b[r['seed']]['pair_win'] for r in rr))
            agg.append(z)
    # Predeclared method screen: >=1pp mean boundary top-1 benefit, >=4/5 seed wins,
    # <=0.5pp ordinary-token degradation, in each length condition.
    eligible=[w for w in (.05,.25,.5) if all(a['boundary_delta']>=.01 and a['ordinary_delta']>=-.005 and a['boundary_win_seeds']>=4 for a in agg if a['weight']==w)]
    print(json.dumps(dict(scope='synthetic_cpu_low_rank_method_only',runs=len(rows),updates=sum(r['steps'] for r in rows),screen_eligible=eligible,aggregate=agg,rows=rows),indent=2))
if __name__=='__main__':main()
