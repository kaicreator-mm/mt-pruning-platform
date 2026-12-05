"""Common-denominator canonical path contrast, with bounded derivative.
CE control and CE+path use identical data and computation schedule.
"""
import torch
import torch.nn.functional as F

def path_coeff(correct_nll, wrong_nll, denom, weight):
    if denom <= 0 or weight < 0:
        raise ValueError('invalid scale')
    margin = (wrong_nll.detach() - correct_nll.detach()) / denom
    loss = weight * F.softplus(-margin)
    coeff = weight * torch.sigmoid(-margin) / denom
    return margin, loss, coeff

def self_test():
    torch.manual_seed(127)
    for weight in (0., .125):
        for n,m in ((1,3),(6,3),(5,5)):
            p=torch.randn(7,11,dtype=torch.float64,requires_grad=True)
            a=F.cross_entropy(p[:n],torch.arange(n)%11,reduction='sum')
            b=F.cross_entropy(p[:m],(torch.arange(m)+1)%11,reduction='sum')
            d=max(n,m)
            margin,loss,coeff=path_coeff(a,b,d,weight)
            expected=.5*a/n+weight*F.softplus((a-b)/d)
            g=torch.autograd.grad(expected,p,retain_graph=True)[0]
            actual=.5*a/n+coeff*a-coeff*b
            h=torch.autograd.grad(actual,p)[0]
            assert torch.allclose(g,h,rtol=1e-12,atol=1e-12)
            assert abs(float(loss)-float(weight*F.softplus((a-b).detach()/d)))<1e-12
            assert 0<=float(coeff)<=weight/d
    for c,w in ((1000.,1.),(1.,1000.)):
        a,b=torch.tensor(c),torch.tensor(w)
        assert all(torch.isfinite(v).item() for v in path_coeff(a,b,1,.125))
    print('PASS 6 exact gradient comparisons, 2 extreme margins; CPU float64')
if __name__=='__main__': self_test()
