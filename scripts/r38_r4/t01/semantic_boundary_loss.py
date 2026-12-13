"""T01 method-only objective: response CE + first semantic divergence pair loss.
No tokenizer, dataset, fit loader, model checkpoint, or training launcher."""
import torch
import torch.nn.functional as F
def boundary_loss(logits,good,bad):
    if logits.ndim!=1 or type(good) is not int or type(bad) is not int or good==bad or not (0<=good<logits.numel() and 0<=bad<logits.numel()):
        raise ValueError('matched distinct next-token alternatives required')
    if not bool(torch.isfinite(logits).all()):raise ValueError('nonfinite logits')
    return F.softplus(logits[bad].float()-logits[good].float())
def objective(response_logits,targets,position,bad,weight=0.):
    if response_logits.ndim!=2 or targets.ndim!=1 or response_logits.shape[0]!=targets.numel() or targets.dtype!=torch.long or not (0<=position<targets.numel()) or not (0<=weight<=1):
        raise ValueError('aligned response and bounded weight')
    ce=F.cross_entropy(response_logits,targets)
    pair=boundary_loss(response_logits[position],int(targets[position]),bad)
    return ce+weight*pair
def self_test():
    torch.set_num_threads(1)
    x=torch.tensor([[2.,1.,-1.],[0.,1.,2.],[1.,-1.,2.]],requires_grad=True)
    t=torch.tensor([0,1,2])
    ce=F.cross_entropy(x,t)
    a=objective(x,t,1,2,0.)
    assert torch.equal(a,ce)
    g0=torch.autograd.grad(a,x)[0]
    g1=torch.autograd.grad(objective(x,t,1,2,.25),x)[0]
    d=g1-g0
    assert torch.equal(d[0],torch.zeros(3)) and torch.equal(d[2],torch.zeros(3))
    assert d[1,1]<0 and d[1,2]>0 and abs(float(d[1].sum()))<1e-7
    before=boundary_loss(x[1],1,2)
    after=boundary_loss(x[1]-0.1*d[1],1,2)
    assert after<before
    assert torch.isfinite(boundary_loss(torch.tensor([1000.,-1000.]),1,0))
    assert abs(float(boundary_loss(torch.tensor([0.,1.]),1,0)-boundary_loss(torch.tensor([10.,11.]),1,0)))<1e-7
    for bad in (1,-1,3):
        try:objective(x,t,1,bad,.25)
        except ValueError:pass
        else:raise AssertionError('invalid pair accepted')
    print('PASS: CE equivalence, localized gradient, correct/wrong signs, pair descent, finite extreme, shift invariance, invalid pairs rejected')
if __name__=='__main__':self_test()
