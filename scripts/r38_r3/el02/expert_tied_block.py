"""R3 preactivation: explicit visit-aware composition; no base module ownership.

Unobserved baseline invokes the original Block verbatim. Observed baseline uses
source-aligned explicit operations; its parity must be qualified independently.
"""
import torch
from torch import nn
from torch.nn import functional as F
from visit_attention import VisitAttention
from visit_router import VisitRouter,moe_visit

NORMS={'n1':2048,'n2':2048,'qn':128,'kn':128}

class VisitNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta=nn.ParameterDict({k:nn.Parameter(torch.zeros(n,dtype=torch.float32)) for k,n in NORMS.items()})

    def forward(self,block,name,x,*,visit,enabled=True):
        if type(visit) is not int or visit not in (0,1):raise ValueError('only two fixed visits')
        base=getattr(block,name);w=base.weight
        if tuple(w.shape)!=(NORMS[name],) or w.dtype!=torch.float32 or w.requires_grad or any(p.requires_grad for p in base.parameters()):
            raise ValueError('frozen HyV3 norm')
        if visit==0 or not enabled:return base(x)
        z=x.float()
        return (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-5)*(w+self.delta[name])).to(x.dtype)


def frozen_route(x,router,bias,*,visit,enabled=False):
    if enabled:raise ValueError('frozen route only')
    # Reuse the validated source-aligned routing operation without adapter state.
    return VisitRouter.forward(None,x,router,bias,visit=visit,enabled=False)


class ExpertTiedBlock(nn.Module):
    """Single physical block, optional single-axis or combined visit-1 deltas."""
    def __init__(self,axis,rank=4,*,seed=0):
        super().__init__()
        if axis not in ('control','router','attention','combined'):raise ValueError('axis')
        self.axis=axis
        self.attention=VisitAttention(rank,seed=seed) if axis in ('attention','combined') else None
        self.router=VisitRouter(rank,seed=seed) if axis in ('router','combined') else None
        self.norm=VisitNorm() if axis=='combined' else None

    def forward(self,block,x,*,visit,enabled=True,observe_kv=None,observe_route=None):
        if type(visit) is not int or visit not in (0,1):raise ValueError('only two fixed visits')
        active=visit==1 and enabled and self.axis!='control'
        if not active and observe_kv is None and observe_route is None:return block(x)
        if any(p.requires_grad for p in block.parameters()):raise ValueError('frozen base required')
        if not active or self.attention is None:
            z=VisitAttention.forward(self,block,x,visit=visit,enabled=False,observe=observe_kv)
        else:
            normalize=None if self.norm is None else lambda name,t:self.norm(block,name,t,visit=visit)
            z=self.attention(block,x,visit=visit,observe=observe_kv,normalize=normalize)
        y=block.n2(z) if not active or self.norm is None else self.norm(block,'n2',z,visit=visit)
        if active and self.router is not None:
            return z+moe_visit(block.mlp,y,self.router,visit=visit,observe=observe_route)
        if observe_route is None:return z+block.mlp(y)
        return z+moe_visit(block.mlp,y,frozen_route,visit=visit,enabled=False,observe=observe_route)

    def project(self,block,name,x,*,visit,enabled=True):
        if enabled:raise ValueError('frozen projection only')
        return VisitAttention.project(self,block,name,x,visit=visit,enabled=False)
