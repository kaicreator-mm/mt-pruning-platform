"""Synthetic CPU joint action screen, no real model, corpus or qualification."""
import json, statistics as st, torch
from torch import nn
from torch.nn import functional as F
SEEDS=(503,509,521,523,541)
REGIMES=('disjoint','overlap_shift','null')
D,V,E,K,STEPS=20,12,8,2,150
COST=torch.tensor([a.bit_count() for a in range(8)])
def run(seed,regime):
    torch.manual_seed(seed)
    W=torch.randn(D,D)/D**.5; H=torch.randn(D,V)/D**.5
    R=torch.randn(D,E)/D**.5; R2=torch.randn(D,E)/D**.5
    experts=torch.randn(E,D,D)/D**.5; table=torch.randn(64,D)*.45
    def visit(x):return x+.5*torch.tanh(x@W)
    def route(x,modified):
        s=x@R; idx=s.topk(K,dim=-1).indices
        if modified:
            new=s+.65*(x@R2); outside=torch.ones_like(s,dtype=torch.bool);outside.scatter_(1,idx,False)
            a,b=new.masked_fill(~outside,-torch.inf).max(-1);c,d=new.gather(1,idx).min(-1)
            replacement=idx.clone();replacement.scatter_(1,d[:,None],b[:,None]);idx=torch.where((a>c)[:,None],replacement,idx)
        return x+.65*torch.tanh(torch.einsum('nd,nkdh->nkh',x,experts[idx]).mean(1))
    def panel(n,offset,phase):
        g=torch.Generator().manual_seed(seed*10000+offset)
        x=torch.randn(n,D,generator=g); key=torch.randint(64,(n,),generator=g);known=key<48;m=table[key]*known[:,None];u=visit(x)
        logits=[]
        for a in range(8):
            h=u+m if a&1 else u;h=visit(h) if a&2 else h;logits.append(route(h,bool(a&4))@H)
        logits=torch.stack(logits,1);pred=logits.argmax(-1)
        active=torch.stack([known&(x[:,0]>.2),x[:,1]>.2,x[:,2]>.2],-1)
        if regime=='disjoint':active=active&(torch.arange(3)[None,:]==x[:,:3].argmax(1)[:,None])
        elif regime=='null':active[:]=False
        elif phase=='test':active[:,1]=x[:,1]>.8;active[:,2]=x[:,2]>-.2
        teacher=active.long()@torch.tensor([1,2,4]);target=logits[torch.arange(n),teacher]
        if regime=='overlap_shift':target=target+.10*torch.randn(n,V,generator=g)
        y=target.argmax(-1);z=logits[:,0].topk(2,dim=-1).values
        feat=torch.cat([F.normalize(x,dim=-1)*D**.5,F.normalize(u,dim=-1)*D**.5,(z[:,0]-z[:,1])[:,None],known.float()[:,None],m],-1)
        return feat,pred,y,known,teacher
    tr=panel(3072,11,'train');cal=panel(4096,29,'cal');te=panel(8192,47,'test')
    x,p,y,_,_=tr; lab=1+(p[:,1:]==y[:,None]).long()-(p[:,0]==y).long()[:,None]
    model=nn.Sequential(nn.Linear(x.shape[-1],48),nn.Tanh(),nn.Linear(48,21));opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.005)
    g=torch.Generator().manual_seed(seed*10000+71)
    for _ in range(STEPS):
        ix=torch.randint(len(x),(128,),generator=g);loss=F.cross_entropy(model(x[ix]).reshape(-1,3),lab[ix].reshape(-1));opt.zero_grad();loss.backward();opt.step()
    def scores(p):
        with torch.no_grad():
            q=model(p[0]).reshape(-1,7,3).softmax(-1);return torch.cat([torch.zeros(len(q),1),q[:,:,2]-q[:,:,0]],1)
    def choose(s,mode,t,penalty):
        ss=s-penalty*COST
        if mode=='independent':return ((ss[:,[1,2,4]]>t).long()*torch.tensor([1,2,4])).sum(1)
        if mode=='exclusive':
            vv,ii=ss[:,[1,2,4]].max(1);return torch.where(vv>t,torch.tensor([1,2,4])[ii],0)
        vv,ii=ss[:,1:].max(1);return torch.where(vv>t,ii+1,0)
    def metric(p,a):
        _,pred,y,known,teacher=p;before=pred[:,0]==y;after=pred[torch.arange(len(y)),a]==y;delta=after.float()-before.float()
        return dict(acc=float(after.float().mean()),base=float(before.float().mean()),delta=float(delta.mean()),harm=float((before&~after).float().mean()),fix=float((~before&after).float().mean()),coverage=float((a!=0).float().mean()),mean_actions=float(COST[a].float().mean()),multi=float((COST[a]>1).float().mean()),inactive_delta=float(delta[teacher==0].mean()),unseen_delta=float(delta[~known].mean()))
    cs,ts=scores(cal),scores(te);rows=[]
    for mode in ('independent','exclusive','joint'):
        choices=[]
        for penalty in (0.,.025,.05,.1,.2):
            for t in (0.,.025,.05,.075,.1,.15,.2,.3,.4,.5,1.):
                z=metric(cal,choose(cs,mode,t,penalty))
                if z['harm']<=.0025 and z['mean_actions']<=.5:choices.append((z['delta'],-z['mean_actions'],t,penalty))
        _,_,t,penalty=max(choices) if choices else (0,0,1.,0.)
        a=choose(ts,mode,t,penalty);z=metric(te,a);z.update(seed=seed,regime=regime,mode=mode,threshold=t,penalty=penalty);rows.append(z)
    for name,action in [('always_all',7),('memory_only',1),('loop_only',2),('route_only',4)]:
        z=metric(te,torch.full((len(te[2]),),action));z.update(seed=seed,regime=regime,mode=name);rows.append(z)
    a=choose(ts,'joint',rows[2]['threshold'],rows[2]['penalty']);g=torch.Generator().manual_seed(seed+177)
    z=metric(te,a[torch.randperm(len(a),generator=g)]);z.update(seed=seed,regime=regime,mode='random_matched_joint');rows.append(z)
    return rows

def main():
    torch.set_num_threads(2); rows=[x for seed in SEEDS for regime in REGIMES for x in run(seed,regime)];agg=[]
    for r in REGIMES:
        for m in ('independent','exclusive','joint','always_all','memory_only','loop_only','route_only','random_matched_joint'):
            rr=[x for x in rows if x['regime']==r and x['mode']==m];ag={k:st.mean(x[k] for x in rr) for k in ('acc','base','delta','harm','fix','coverage','mean_actions','multi','inactive_delta','unseen_delta')};ag.update(regime=r,mode=m,positive_seeds=sum(x['delta']>0 for x in rr));agg.append(ag)
    get=lambda r,m:next(x for x in agg if (x['regime'],x['mode'])==(r,m))
    # Frozen screen: joint adds >=.5pp over both controls under shift, disjoint within .5pp of exclusive, >=4/5 wins vs base in each, harm<=.5pp, inactive loss<=1pp, avg actions<=.55, null loss<=.25pp.
    q=get('overlap_shift','joint');d=get('disjoint','joint');n=get('null','joint')
    passed=q['delta']>=max(get('overlap_shift','independent')['delta'],get('overlap_shift','exclusive')['delta'])+.005 and d['delta']>=get('disjoint','exclusive')['delta']-.005 and min(q['positive_seeds'],d['positive_seeds'])>=4 and min(q['delta'],d['delta'])>0 and max(q['harm'],d['harm'])<=.005 and min(q['inactive_delta'],d['inactive_delta'])>=-.01 and max(q['mean_actions'],d['mean_actions'])<=.55 and n['delta']>=-.0025
    print(json.dumps(dict(scope='synthetic_cpu_joint_action_interference',runs=len(SEEDS)*len(REGIMES),updates=len(SEEDS)*len(REGIMES)*STEPS,comparisons=len(rows),screen_eligible=passed,aggregate=agg,rows=rows),indent=2))
if __name__=='__main__':main()
