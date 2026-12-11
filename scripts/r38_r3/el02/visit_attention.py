"""R3 preactivation: visit-specific Q/K/V/O deltas on frozen HyV3 projections.
Full-prefix reference only; no persistent KV cache, model loading or GPU authority.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

SHAPES={'q':(4096,2048),'k':(512,2048),'v':(512,2048),'o':(2048,4096)}


class ProjectionDelta(nn.Module):
    def __init__(self, shape, rank, rng):
        super().__init__()
        out,inp=shape
        self.A=nn.Parameter(torch.empty(rank,inp,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5),generator=rng)
        self.B=nn.Parameter(torch.zeros(out,rank,dtype=torch.float32))

    def forward(self,x):
        return F.linear(F.linear(x.float(),self.A),self.B)


class VisitAttention(nn.Module):
    def __init__(self, rank=4, *, seed=0):
        super().__init__()
        if type(rank) is not int or rank not in (4,16,32):raise ValueError('rank')
        rng=torch.Generator(device='cpu').manual_seed(seed)
        self.deltas=nn.ModuleDict({k:ProjectionDelta(s,rank,rng) for k,s in SHAPES.items()})

    def project(self, block, name, x, *, visit, enabled=True):
        if type(visit) is not int or visit not in (0,1):raise ValueError('only two fixed visits')
        base=getattr(block,name)
        w=base.weight
        if tuple(w.shape)!=SHAPES[name] or w.requires_grad or getattr(base,'adapt',False) or any(p.requires_grad for p in base.parameters()):
            raise ValueError('frozen projection geometry')
        y=base(x)
        if visit==1 and enabled:
            delta=self.deltas[name](x)
            y=y+delta.to(y.dtype)
        return y

    def forward(self, block, x, *, visit, enabled=True, observe=None, normalize=None):
        if x.ndim!=3 or x.shape[-1]!=2048 or x.shape[1]<1:raise ValueError('HyV3 input shape')
        if type(visit) is not int or visit not in (0,1):raise ValueError('only two fixed visits')
        b,n,_=x.shape
        def norm(name,z):return getattr(block,name)(z) if normalize is None else normalize(name,z)
        y=norm('n1',x)
        def project(name,z):return self.project(block,name,z,visit=visit,enabled=enabled)
        q=norm('qn',project('q',y).reshape(b,n,32,128).transpose(1,2))
        k=norm('kn',project('k',y).reshape(b,n,4,128).transpose(1,2))
        v=project('v',y).reshape(b,n,4,128).transpose(1,2)
        inv=1./(11158840.0**(torch.arange(0,128,2,device=x.device,dtype=torch.float32)/128))
        t=torch.arange(n,device=x.device,dtype=torch.float32)[:,None]*inv;emb=torch.cat((t,t),-1)
        c=emb.cos().to(x.dtype);s=emb.sin().to(x.dtype)
        def rot(z):
            a,b=z.chunk(2,-1);return z*c+torch.cat((-b,a),-1)*s
        q=rot(q);k=rot(k)
        if observe is not None:observe(visit,k.detach().clone(),v.detach().clone())
        k=k.repeat_interleave(8,dim=1);v=v.repeat_interleave(8,dim=1)
        a=q@k.transpose(-2,-1)*128**-0.5
        a=a.masked_fill(torch.ones((n,n),device=x.device,dtype=torch.bool).triu(1),float('-inf'))
        z=(a.softmax(-1,dtype=torch.float32).to(x.dtype)@v).transpose(1,2).contiguous().reshape(b,n,-1)
        return x+project('o',z)
