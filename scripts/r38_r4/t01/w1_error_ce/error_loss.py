"""Matched error-focused response CE. No teacher or new labels."""
import torch
import torch.nn.functional as F
def parts(logits,target,focused):
    ce=F.cross_entropy(logits,target,reduction='none')
    # Stop gradient through difficulty; every target remains supervised.
    weight=1.+.5*(logits.detach().argmax(-1)!=target).to(ce.dtype) if focused else torch.ones_like(ce)
    return (ce*weight).sum(),weight.sum()
def self_test():
    logits=torch.tensor([[4.,0.,-2.],[2.,3.,0.],[0.,3.,2.]],requires_grad=True);target=torch.tensor([0,0,2])
    a,b=parts(logits,target,False);c,d=parts(logits,target,True)
    assert torch.allclose(a/b,F.cross_entropy(logits,target))
    assert float(b)==3. and float(d)==4.
    c.backward();assert torch.isfinite(logits.grad).all()
    e,f=parts(logits.detach(),logits.detach().argmax(-1),True)
    assert float(f)==3.
    return dict(uniform_equivalence=True,wrong_token_weight_1p5=True,detached_finite_gradient=True,all_correct_equivalence=True,global_normalization=True)
