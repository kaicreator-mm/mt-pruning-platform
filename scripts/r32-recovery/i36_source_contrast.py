"""Source-conditioned paired likelihood; serial exact gradient, bounded memory."""
import math
import torch
import torch.nn.functional as F


def nll(model, prompt, target, device):
    assert prompt and target and len(prompt)+len(target)<=512
    x=torch.tensor([prompt+target],dtype=torch.long,device=device)
    z=model(x)[0,len(prompt)-1:-1].float()
    return F.cross_entropy(z,x[0,len(prompt):],reduction='mean')


def pair_scores(model, pair, device):
    a,b=pair
    assert a['role']!=b['role'] and a['target_ids']!=b['target_ids']
    with torch.no_grad():
        # For each fixed target, compare the correct vs alternative source.
        return [[float(nll(model,p['prompt_ids'],t['target_ids'],device)) for p in (t,w)] for t,w in ((a,b),(b,a))]


def pair_backward(model,pair,device,ce_weight=.125,aux_weight=.25,scale=4.):
    assert len(pair)==2 and scale>0 and aux_weight>=0
    a,b=pair
    vals=pair_scores(model,pair,device)
    assert all(math.isfinite(v) for row in vals for v in row)
    # Exact derivative of softplus(scale*(NLLcorrect-NLLcrossed))/scale.
    margins=[cross-good for good,cross in vals]
    coeff=[aux_weight*.5*torch.sigmoid(torch.tensor(-scale*m,dtype=torch.float64)).item() for m in margins]
    for (t,w),c in zip(((a,b),(b,a)),coeff):
        (nll(model,t['prompt_ids'],t['target_ids'],device)*(ce_weight+c)).backward()
        if aux_weight:
            (nll(model,w['prompt_ids'],t['target_ids'],device)*(-c)).backward()
    loss=sum(float(F.softplus(torch.tensor(-scale*m,dtype=torch.float64)))/scale for m in margins)*.5
    return dict(nll=vals,source_margins=margins,contrast_loss=loss,ce_weight=ce_weight,auxiliary_weight=aux_weight)


def selftest():
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.emb=torch.nn.Embedding(17,7);self.head=torch.nn.Linear(7,17)
        def forward(self,x):return self.head(self.emb(x).cumsum(1))
    torch.manual_seed(127)
    a=dict(role='request',prompt_ids=[1,2,3],target_ids=[4,5,6]);b=dict(role='future',prompt_ids=[1,7,8,2],target_ids=[9,6])
    for weight in (0.,.25):
        model=Toy(); expected=[]
        losses=[];base=0
        for t,w in ((a,b),(b,a)):
            g=nll(model,t['prompt_ids'],t['target_ids'],'cpu');c=nll(model,w['prompt_ids'],t['target_ids'],'cpu');base+=.125*g;losses.append(F.softplus(4*(g-c))/4)
        full=base+weight*.5*sum(losses);full.backward()
        expected=[p.grad.clone() for p in model.parameters()];model.zero_grad(set_to_none=True)
        stats=pair_backward(model,[a,b],'cpu',aux_weight=weight)
        assert all(torch.allclose(p.grad,g,atol=2e-7,rtol=2e-5) for p,g in zip(model.parameters(),expected))
        assert abs(stats['contrast_loss']-float(torch.stack(losses).mean().detach()))<1e-6
    # Identical source gives zero relative margin (not a false positive preference).
    b['prompt_ids']=a['prompt_ids'];vals=pair_scores(model,[a,b],'cpu');assert all(g==c for g,c in vals)
    print('PASS: serial gradient equals full autograd (CE and contrast), unequal prompt/target lengths, identical-source null')


if __name__=='__main__':selftest()
