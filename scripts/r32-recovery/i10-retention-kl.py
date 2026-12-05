"""Top-k plus complement categorical KL for incumbent preservation.
Reference distribution comes from same frozen training representation before update.
Not full-vocabulary KL; complement is one event. Only response tokens incl EOS.
"""
import torch

def make_cache(logits, k=32, chunk=16):
    if logits.ndim != 2 or not 0 < k < logits.shape[1] or chunk < 1:
        raise ValueError('shape/k/chunk')
    ids=[]; logs=[]
    with torch.no_grad():
        for x in logits.detach().split(chunk):
            x=x.float()
            if not torch.isfinite(x).all(): raise FloatingPointError('reference')
            v,i=x.topk(k,dim=-1)
            z=torch.logsumexp(x,dim=-1,keepdim=True)
            tail=torch.logsumexp(x.scatter(1,i,-torch.inf),dim=-1,keepdim=True)-z
            lp=torch.cat((v-z,tail),dim=1)
            if not torch.isfinite(lp).all(): raise FloatingPointError('reference bucket')
            ids.append(i.cpu()); logs.append(lp.cpu())
    return dict(ids=torch.cat(ids),log_probs=torch.cat(logs),vocab=logits.shape[1])

def retention_kl(logits, cache, chunk=16):
    i=cache['ids']; p=cache['log_probs']; n,v=logits.shape
    if v!=cache['vocab'] or i.shape[0]!=n or p.shape!=(n,i.shape[1]+1) or not 0<i.shape[1]<v or chunk<1 or n==0:
        raise ValueError('cache shape')
    loss=logits.new_zeros((),dtype=torch.float32)
    for j in range(0,n,chunk):
        x=logits[j:j+chunk].float(); ids=i[j:j+chunk].to(x.device); lp=p[j:j+chunk].to(x.device)
        if not torch.isfinite(x).all() or not torch.isfinite(lp).all(): raise FloatingPointError('student/reference')
        z=torch.logsumexp(x,dim=-1,keepdim=True)
        top=x.gather(1,ids)-z
        tail=torch.logsumexp(x.scatter(1,ids,-torch.inf),dim=-1,keepdim=True)-z
        q=torch.cat((top,tail),dim=1)
        loss=loss+(lp.exp()*(lp-q)).sum()
    return loss/n

def selftest():
    torch.manual_seed(127)
    t=torch.randn(5,17)*3
    s=(t+torch.randn_like(t)*.7).requires_grad_()
    c=make_cache(t,4,2)
    loss=retention_kl(s,c,2);g=torch.autograd.grad(loss,s)[0]
    fullp=t.softmax(-1);fullq=s.softmax(-1);ids=c['ids']
    mask=torch.ones_like(t,dtype=torch.bool).scatter(1,ids,False)
    p=torch.cat((fullp.gather(1,ids),(fullp*mask).sum(1,keepdim=True)),1)
    q=torch.cat((fullq.gather(1,ids),(fullq*mask).sum(1,keepdim=True)),1)
    exact=(p*(p.log()-q.log())).sum()/len(t)
    eg=torch.autograd.grad(exact,s)[0]
    at=t.clone().requires_grad_();zero=retention_kl(at,c,2);zg=torch.autograd.grad(zero,at)[0]
    extreme=torch.tensor([[100.,99.,-120.,-121.,-122.]],requires_grad=True)
    ex=make_cache(extreme.detach(),2); el=retention_kl(extreme,ex); egrad=torch.autograd.grad(el,extreme)[0]
    err=float((loss-exact).abs());ge=float((g-eg).abs().max());ze=float(zg.abs().max())
    assert err<1e-6 and ge<1e-6 and abs(float(zero))<1e-6 and ze<1e-6
    assert torch.isfinite(el) and torch.isfinite(egrad).all()
    print(dict(loss_error=err,gradient_max_error=ge,anchor_zero=float(zero),anchor_grad_max=ze,extreme_loss=float(el)))
if __name__=='__main__': selftest()
