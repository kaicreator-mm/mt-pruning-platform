"""Preactivation CPU preparation for explicit visit-specific HyV3 routing.
No model loading, runtime patching or GPU authorization. Caller owns the base MoE.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class VisitRouter(nn.Module):
    def __init__(self, rank=4, *, seed=0):
        super().__init__()
        if type(rank) is not int or rank not in (4,16,32):
            raise ValueError('rank')
        rng=torch.Generator(device='cpu').manual_seed(seed)
        self.A=nn.Parameter(torch.empty(rank,2048,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5),generator=rng)
        self.B=nn.Parameter(torch.zeros(64,rank,dtype=torch.float32))

    def forward(self, x, router, bias, *, visit, enabled=True):
        if type(visit) is not int or visit not in (0,1):
            raise ValueError('only two fixed visits')
        if x.ndim!=2 or x.shape[1]!=2048 or router.shape!=(64,2048) or bias.shape!=(64,) or router.dtype!=torch.float32 or bias.dtype!=torch.float32 or router.requires_grad or bias.requires_grad:
            raise ValueError('frozen HyV3 geometry')
        logits=F.linear(x.float(),router)
        if visit==1 and enabled:
            logits=logits+F.linear(F.linear(x.float(),self.A),self.B)
        p=logits.sigmoid()
        ids=(p+bias).topk(8,dim=-1,sorted=False).indices
        weights=p.gather(1,ids)
        weights=weights/(weights.sum(-1,keepdim=True)+1e-20)*2.826
        return ids,weights


def moe_visit(moe,x,adapter,*,visit,enabled=True,observe=None):
    """Preserve original aggregation order and physical expert/shared objects.

    Explicit invocation only. No expert copies or base module registration.
    Actual packed/native parity is still required after admission.
    """
    shape=x.shape;v=x.reshape(-1,2048)
    ids,weights=adapter(v,moe.router,moe.bias,visit=visit,enabled=enabled)
    z=torch.zeros_like(v)
    for i in ids.unique().tolist():
        row,slot=torch.where(ids==i);u=v[row]
        y=moe.down(F.silu(moe.gate(u,i))*moe.up(u,i),i)
        z.index_add_(0,row,(y*weights[row,slot,None]).to(v.dtype))
    if observe is not None:
        observe(visit,ids.detach().clone(),weights.detach().clone())
    return (z+moe.shared(v)).reshape(shape)
