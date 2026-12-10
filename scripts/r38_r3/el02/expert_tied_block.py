"""R3 preactivation: explicit visit-aware composition; no base module ownership.

The caller supplies the frozen HyV3 Block and uses one adapter per physical layer.
The first visit and disabled path invoke the original Block verbatim.
"""
import torch
from torch import nn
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
        if visit==0 or not enabled or self.axis=='control':return block(x)
        if any(p.requires_grad for p in block.parameters()):raise ValueError('frozen base required')
        if self.attention is None:
            # Explicit source-aligned frozen attention, no additional parameters.
            z=VisitAttention.forward(self,block,x,visit=0,enabled=False,observe=observe_kv)
        else:
            normalize=None if self.norm is None else lambda name,t:self.norm(block,name,t,visit=1)
            z=self.attention(block,x,visit=1,observe=observe_kv,normalize=normalize)
        y=block.n2(z) if self.norm is None else self.norm(block,'n2',z,visit=1)
        if self.router is None:return z+block.mlp(y)
        return z+moe_visit(block.mlp,y,self.router,visit=1,observe=observe_route)

    def project(self,block,name,x,*,visit,enabled=True):
        # Used only by the router-only frozen attention path.
        if visit!=0 or enabled:raise ValueError('frozen projection only')
        return VisitAttention.project(self,block,name,x,visit=0,enabled=False)
