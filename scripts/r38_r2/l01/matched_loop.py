"""Actual shared-window recurrence and parameter/visit matched controls.
Full causal prefix packed reference only; no native KV equivalence claim.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

class WindowAdapter(nn.Module):
    def __init__(self,width=2048,rank=4):
        super().__init__()
        self.A=nn.Parameter(torch.empty(rank,width,dtype=torch.float32))
        self.B=nn.Parameter(torch.empty(width,rank,dtype=torch.float32))
        self.g=nn.Parameter(torch.zeros(width,dtype=torch.float32))
        self.b=nn.Parameter(torch.zeros((),dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        nn.init.normal_(self.B,std=.01)
    @staticmethod
    def norm(x):
        x=x.float()
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)
    def delta(self,feature,anchor):
        d=F.linear(F.linear(self.norm(feature),self.A),self.B)
        limit=.1*torch.linalg.vector_norm(anchor.float(),dim=-1,keepdim=True)
        return d*torch.minimum(torch.ones_like(limit),limit/torch.linalg.vector_norm(d,dim=-1,keepdim=True).clamp_min(1e-12))
    def gate(self,u):
        return .5*torch.tanh(self.norm(u)@self.g+self.b).unsqueeze(-1)
    def branch(self,h,u,visit,mode,enabled=True):
        if not enabled:return u,None
        if mode=='sequential_shared_block':
            # Original R1 transition, preserve shared parameters and causal full prefix.
            z=(h.float()+.125*(u.float()-h.float())+self.delta(u,h)).to(h.dtype)
            v=visit(z,1)
            contribution=v.float()-u.float()
        elif mode=='parallel_nonrecurrent_branch':
            # Branch depends on h and adapter only, never on u.
            z=(h.float()+self.delta(h,h)).to(h.dtype)
            v=visit(z,1)
            contribution=v.float()-u.float()
        elif mode=='parameter_only_nonrecurrent_residual':
            contribution=self.delta(u,u)
        else:raise ValueError(mode)
        y=(u.float()+self.gate(u)*contribution).to(u.dtype)
        return y,contribution

def window_forward(model,embedding,adapter,arm,*,grad=False,enabled=True,observe=None):
    calls=[]
    def block(x,l,visit):
        calls.append((l,visit))
        return checkpoint(model.blocks[l],x,use_reentrant=False) if grad else model.blocks[l](x)
    if arm['window'] is None:
        h=embedding
        for l in range(48):h=block(h,l,0)
    else:
        first,last=arm['window'];h=embedding
        for l in range(first):h=block(h,l,0)
        def visit(x,j):
            for l in range(first,last+1):x=block(x,l,j)
            return x
        u=visit(h,0)
        h,delta=adapter.branch(h,u,visit,arm['mode'],enabled)
        if observe is not None:observe['candidate_delta_norm']=float(delta.detach().float().norm()) if delta is not None else None
        for l in range(last+1,48):h=block(h,l,0)
    if observe is not None:
        observe['block_calls']=calls
        observe['routed_expert_calls_per_token']=8*sum(l!=0 for l,_ in calls)
    return model.norm(h)
