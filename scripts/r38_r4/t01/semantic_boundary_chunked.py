"""T01 method-only chunked semantic-boundary response objective.

Works with a callable frozen output head; retains no full response-by-vocabulary
logit matrix. No fit loader, model checkpoint, data assignment, or training entry.
"""
import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

def chunked_objective(hidden, targets, project, position, bad, *, weight=0., chunk_size=8, recompute=True):
    if hidden.ndim != 2 or targets.ndim != 1 or hidden.shape[0] != targets.numel() or targets.dtype != torch.long:
        raise ValueError('aligned 2D response states and 1D long target IDs required')
    n = targets.numel()
    if not n or type(position) is not int or not 0 <= position < n or type(bad) is not int or bad < 0:
        raise ValueError('invalid semantic boundary')
    if type(chunk_size) is not int or chunk_size < 1 or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('invalid weight/chunk')
    if targets.device != hidden.device or bool((targets < 0).any()) or int(targets[position]) == bad:
        raise ValueError('invalid target or pair')
    sums = []
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        local = position - start if start <= position < stop else None
        def part(h, t, local=local):
            logits = project(h).float()
            if logits.ndim != 2 or logits.shape[0] != t.numel() or not bool(torch.isfinite(logits).all()):
                raise ValueError('invalid projected logits')
            if int(t.max()) >= logits.shape[-1] or (local is not None and bad >= logits.shape[-1]):
                raise ValueError('out of vocabulary')
            ce = F.cross_entropy(logits, t, reduction='sum')
            # Add once at the same teacher-forced prefix as the correct token.
            if local is not None:
                pair = F.softplus(logits[local, bad] - logits[local, t[local]])
                return ce, pair
            return ce, ce.new_zeros(())
        if recompute and torch.is_grad_enabled() and hidden.requires_grad:
            sums.append(checkpoint(part, hidden[start:stop], targets[start:stop], use_reentrant=False))
        else:
            sums.append(part(hidden[start:stop], targets[start:stop]))
    ce = torch.stack([a for a, _ in sums]).sum() / n
    pair = torch.stack([b for _, b in sums]).sum()
    return ce + weight * pair

def self_test():
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    n, d, v = 23, 13, 257
    head = torch.randn(v, d)
    t = torch.randint(v, (n,))
    base = torch.randn(n, d)
    comparisons = 0
    for pos in (0, 7, 8, 22):
        bad = (int(t[pos])+1)%v
        for weight in (0., .25, 1.):
            x = base.clone().requires_grad_()
            z = F.linear(x, head).float()
            ref = F.cross_entropy(z,t) + weight*F.softplus(z[pos,bad]-z[pos,t[pos]])
            gref = torch.autograd.grad(ref,x)[0]
            for c in (1, 8, 23, 32):
                for recompute in (False, True):
                    xx = base.clone().requires_grad_()
                    calls = []
                    def project(h):
                        calls.append(h.shape[0])
                        return F.linear(h,head)
                    got=chunked_objective(xx,t,project,pos,bad,weight=weight,chunk_size=c,recompute=recompute)
                    gg=torch.autograd.grad(got,xx)[0]
                    assert torch.allclose(got,ref,atol=3e-6,rtol=2e-6),(pos,weight,c,got,ref)
                    assert torch.allclose(gg,gref,atol=2e-6,rtol=2e-5),(pos,weight,c)
                    assert max(calls)<=c
                    comparisons+=1
    x=base.clone().requires_grad_()
    bad=(int(t[8])+1)%v
    for kwargs in ({'position':23,'bad':bad},{'position':8,'bad':int(t[8])},{'position':8,'bad':v},{'position':8,'bad':bad,'chunk_size':0},{'position':8,'bad':bad,'weight':float('nan')}):
        try:chunked_objective(x,t,lambda h:F.linear(h,head),**kwargs)
        except ValueError:pass
        else:raise AssertionError('invalid input accepted')
    print('PASS matched dense value/hidden gradient:',comparisons,'cases; per-call chunk bound; invalid input 5/5')
if __name__=='__main__':self_test()
