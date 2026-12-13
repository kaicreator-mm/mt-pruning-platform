"""Synthetic CPU mechanism screen: matched recurrent/parallel branch and gate.
No Hy-MT3 assets, corpus, or qualification. Constructed teacher regimes only.
"""
import json,statistics,torch
from torch import nn
from torch.nn import functional as F

SEEDS=(101,103,107,109,113)
MODES=('PAR_ADAPT','LOOP_ADAPT')
OBJECTIVES=('CE','SELECTIVE_RETENTION')
STEPS=160

def run(seed,regime,mode,objective):
    torch.manual_seed(seed)
    d,v,rank=24,12,4
    W=torch.randn(d,d)/d**.5; W2=torch.randn(d,d)/d**.5
    head=torch.randn(d,v)/d**.5
    # Frozen shared two-stage block, neither student nor teacher learned.
    def visit(x):return x+.7*torch.tanh(torch.tanh(x@W)@W2)
    # Synthetic task alternates one-visit and extra-visit targets. Symmetric
    # parallel control regime avoids interpreting a designed task as general evidence.
    def panel(n,offset):
        g=torch.Generator().manual_seed(seed*10000+offset)
        h=torch.randn(n,d,generator=g); u=visit(h)
        active=h[:,0]>0
        p=visit(h+.125*torch.tanh(h))
        r=visit(u)
        extra=r if regime=='recurrence' else p
        y=torch.where(active[:,None],extra,u)@head
        return h,u,y.argmax(-1),active
    tr=panel(768,11);te=panel(2048,29)
    a=nn.Parameter(torch.randn(d,rank)*.1);b=nn.Parameter(torch.randn(rank,d)*.01)
    gate=nn.Parameter(torch.zeros(d));bias=nn.Parameter(torch.zeros(()))
    # Same adapter and parameter count for two adaptive arms. Fixed ablation
    # has d fewer effective parameters and is not the primary matched control.
    opt=torch.optim.AdamW([a,b,gate,bias],lr=.015,weight_decay=0.)
    g=torch.Generator().manual_seed(seed*10000+71)
    def pred(h,u):
        f=h if mode=='PAR_ADAPT' else u
        delta=(F.normalize(f,dim=-1)*d**.5@a)@b
        limit=.1*h.norm(dim=-1,keepdim=True)
        delta=delta*torch.minimum(torch.ones_like(limit),limit/delta.norm(dim=-1,keepdim=True).clamp_min(1e-8))
        z=h+delta if mode=='PAR_ADAPT' else h+.125*(u-h)+delta
        branch=visit(z)
        alpha=.5*torch.tanh(bias if mode=='LOOP_FIXED' else F.normalize(u,dim=-1)*d**.5@gate+bias)
        y=u+alpha.reshape(-1,1)*(branch-u)
        return y@head,alpha
    with torch.no_grad():
        h,u,y,active=te
        assert torch.equal(pred(h,u)[0],u@head)
    for _ in range(STEPS):
        ix=torch.randint(len(tr[0]),(64,),generator=g);h,u,y,_=(z[ix] for z in tr)
        logits,_=pred(h,u)
        base=u@head
        if objective=='CE':loss=F.cross_entropy(logits,y)
        else:
            # Train-time labels identify frozen-base errors; no evaluation labels
            # enter the gate or inference. Preserve the output on base-correct rows.
            correct=base.argmax(-1)==y
            loss=logits.sum()*0
            if (~correct).any():loss=loss+F.cross_entropy(logits[~correct],y[~correct])
            if correct.any():loss=loss+2.*F.mse_loss(logits[correct],base[correct])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():
        h,u,y,active=te;z,alpha=pred(h,u);base=u@head
        acc=lambda l,m:float((l.argmax(-1)[m]==y[m]).float().mean())
        all_=torch.ones_like(active)
        return dict(seed=seed,regime=regime,mode=mode,objective=objective,steps=STEPS,accuracy=acc(z,all_),base_accuracy=acc(base,all_),active_accuracy=acc(z,active),base_active=acc(base,active),inactive_accuracy=acc(z,~active),base_inactive=acc(base,~active),nll=float(F.cross_entropy(z,y)),base_nll=float(F.cross_entropy(base,y)),gate_abs=float(alpha.abs().mean()),effective_params=2*d*rank+(1 if mode=='LOOP_FIXED' else d+1))

def main():
    torch.set_num_threads(2)
    rows=[run(s,r,m,o) for s in SEEDS for r in ('recurrence','parallel') for m in MODES for o in OBJECTIVES]
    ag=[]
    for r in ('recurrence','parallel'):
        for o in OBJECTIVES:
            p={x['seed']:x for x in rows if x['regime']==r and x['mode']=='PAR_ADAPT' and x['objective']==o}
            for m in MODES:
                rr=[x for x in rows if x['regime']==r and x['mode']==m and x['objective']==o]
                ce={x['seed']:x for x in rows if x['regime']==r and x['mode']==m and x['objective']=='CE'}
                a={k:statistics.mean(x[k] for x in rr) for k in ('accuracy','base_accuracy','active_accuracy','base_active','inactive_accuracy','base_inactive','nll','base_nll','gate_abs')}
                a.update(regime=r,mode=m,objective=o,delta_vs_parallel=statistics.mean(x['accuracy']-p[x['seed']]['accuracy'] for x in rr),wins_vs_parallel=sum(x['accuracy']>p[x['seed']]['accuracy'] for x in rr),inactive_delta=statistics.mean(x['inactive_accuracy']-x['base_inactive'] for x in rr),base_delta=statistics.mean(x['accuracy']-x['base_accuracy'] for x in rr),delta_vs_ce=statistics.mean(x['accuracy']-ce[x['seed']]['accuracy'] for x in rr))
                ag.append(a)
    # Predeclared screen: improve on both frozen base and matched parallel by >=1pp,
    # >=4/5 paired wins over parallel and <=1pp inactive degradation.
    r=next(x for x in ag if x['regime']=='recurrence' and x['mode']=='LOOP_ADAPT' and x['objective']=='SELECTIVE_RETENTION')
    p=next(x for x in ag if x['regime']=='parallel' and x['mode']=='LOOP_ADAPT' and x['objective']=='SELECTIVE_RETENTION')
    eligible=r['base_delta']>=.01 and r['delta_vs_parallel']>=.01 and r['wins_vs_parallel']>=4 and r['inactive_delta']>=-.01 and p['base_delta']>=-.01
    print(json.dumps(dict(scope='synthetic_cpu_retention_method_only',runs=len(rows),updates=sum(x['steps'] for x in rows),eligible=eligible,aggregate=ag,rows=rows),indent=2))
if __name__=='__main__':main()
