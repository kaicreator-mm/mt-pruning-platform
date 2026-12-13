"""CPU-only synthetic fixed-K routing correction screen. No model/corpus assets.
Teacher routing scores are constructed, not available in actual Hy-MT3.
"""
import json,statistics as st,torch
from torch import nn
from torch.nn import functional as F
SEEDS=(433,439,443,449,457)
REGIMES=('localized','shift','null')
D,E,K,V,R=24,16,4,12,4
STEPS=120

def run(seed,regime):
    torch.manual_seed(seed)
    W=torch.randn(D,E)/D**.5; A=torch.randn(D,R)/D**.5; B=torch.randn(R,E)*.8
    experts=torch.randn(E,D,V)/D**.5
    def panel(n,offset,phase):
        g=torch.Generator().manual_seed(seed*10000+offset)
        x=torch.randn(n,D,generator=g)
        if phase=='test' and regime=='shift':x[:,0]-=.65
        base=x@W
        active=x[:,0]+.4*x[:,1]>0
        delta=(x@A)@B
        if regime=='null':delta=delta*0
        if regime=='shift' and phase=='test':delta=delta*.75+.18*torch.randn(n,E,generator=g)
        teacher=base+active[:,None]*delta
        outputs=torch.einsum('nd,edv->nev',x,experts)
        def pred(ids):return outputs.gather(1,ids[:,:,None].expand(-1,-1,V)).mean(1).argmax(-1)
        bi=base.topk(K,dim=-1).indices; ti=teacher.topk(K,dim=-1).indices
        return x,base,teacher,outputs,bi,pred(ti),active
    tr=panel(2048,11,'train');cal=panel(4096,29,'cal');te=panel(8192,47,'test')
    def metric(p,idx):
        x,s,t,o,bi,y,active=p
        def pred(ii):return o.gather(1,ii[:,:,None].expand(-1,-1,V)).mean(1).argmax(-1)
        before=pred(bi)==y; after=pred(idx)==y
        changed=~(idx[:,:,None]==bi[:,None,:]).any(-1).all(-1)
        return dict(base=float(before.float().mean()),acc=float(after.float().mean()),gain=float((~before&after).float().mean()),harm=float((before&~after).float().mean()),changed=float(changed.float().mean()),inactive_delta=float((after.float()-before.float())[~active].mean()),mean_replaced=float((~(idx[:,:,None]==bi[:,None,:]).any(-1)).float().sum(1).mean()),expert_recall=float((idx[:,:,None]==t.topk(K,dim=-1).indices[:,None,:]).any(-1).float().mean()))
    results=[]
    for mode in ('lowrank','gated'):
        torch.manual_seed(seed+500)
        a=nn.Parameter(torch.randn(D,R)*.1);b=nn.Parameter(torch.zeros(R,E));params=[a,b]
        if mode=='gated':
            gate=nn.Parameter(torch.zeros(D)); gb=nn.Parameter(torch.zeros(()));params += [gate,gb]
            correction=lambda x:((x@a)@b)*torch.sigmoid((x@gate+gb)*3)[:,None]
        else:correction=lambda x:(x@a)@b
        opt=torch.optim.AdamW(params,lr=.025,weight_decay=0.)
        g=torch.Generator().manual_seed(seed*10000+71)
        for _ in range(STEPS):
            ix=torch.randint(len(tr[0]),(128,),generator=g);x,s,t,*_=(q[ix] for q in tr)
            loss=F.mse_loss(s+correction(x),t)
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            def candidate(p):
                x,s,t,o,bi,y,active=p;new=s+correction(x)
                full=new.topk(K,dim=-1).indices
                # Replace at most one expert: weakest base member by corrected score vs best outsider.
                outside=torch.ones_like(s,dtype=torch.bool);outside.scatter_(1,bi,False)
                out_score,out_idx=new.masked_fill(~outside,-torch.inf).max(1)
                old_score,old_pos=new.gather(1,bi).min(1)
                margin=out_score-old_score
                one=bi.clone();one.scatter_(1,old_pos[:,None],out_idx[:,None]);return full,one,margin
            cf,co,cm=candidate(cal);tf,to,tm=candidate(te)
            choices=[]
            for threshold in (0.,.1,.2,.4,.6,.8,1.,1.5,2.,3.,5.,100.):
                z=metric(cal,torch.where((cm>threshold)[:,None],co,cal[4]))
                if z['harm']<=.01:choices.append((z['acc']-z['base'],-z['changed'],threshold))
            threshold=max(choices)[2] if choices else 100.
            for strategy,idx in [('global',tf),('single_swap',torch.where((tm>threshold)[:,None],to,te[4]))]:
                z=metric(te,idx);z.update(seed=seed,regime=regime,mode=mode,strategy=strategy,threshold=threshold if strategy=='single_swap' else None,delta=z['acc']-z['base'],params=sum(p.numel() for p in params));results.append(z)
    return results

def main():
    torch.set_num_threads(2)
    rows=[z for s in SEEDS for r in REGIMES for z in run(s,r)]
    agg=[]
    for r in REGIMES:
        for m in ('lowrank','gated'):
            for s in ('global','single_swap'):
                rr=[z for z in rows if (z['regime'],z['mode'],z['strategy'])==(r,m,s)]
                agg.append(dict(regime=r,mode=m,strategy=s,positive_seeds=sum(z['delta']>0 for z in rr),**{k:st.mean(z[k] for z in rr) for k in ('base','acc','delta','gain','harm','changed','inactive_delta','mean_replaced','expert_recall')}))
    get=lambda r,m,s:next(z for z in agg if (z['regime'],z['mode'],z['strategy'])==(r,m,s))
    a=get('localized','gated','single_swap');b=get('shift','gated','single_swap');c=get('null','gated','single_swap')
    # Fixed screen before run: robust gain, low harm, no negative-control regression.
    passed=a['delta']-get('localized','lowrank','single_swap')['delta']>=.01 and a['delta']>=.01 and b['delta']>=.005 and a['positive_seeds']>=4 and b['positive_seeds']>=4 and max(a['harm'],b['harm'])<=.015 and min(a['inactive_delta'],b['inactive_delta'])>=-.01 and c['delta']>=-.0025
    print(json.dumps(dict(scope='synthetic_fixed_topk_routing_only',fits=len(SEEDS)*len(REGIMES)*2,updates=len(SEEDS)*len(REGIMES)*2*STEPS,comparisons=len(rows),screen_eligible=passed,aggregate=agg,rows=rows),indent=2))
if __name__=='__main__':main()
