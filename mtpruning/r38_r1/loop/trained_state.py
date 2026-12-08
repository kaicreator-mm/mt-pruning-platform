"""Fixed two-visit, shared-block recurrent state. Torch training reference.
Full-prefix calls: independent logical visits. Native incremental KV is a
separate implementation witness, not simulated by this class.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

class TrainedLoopState(nn.Module):
    def __init__(self,width=2048,rank=4):
        super().__init__()
        self.A=nn.Parameter(torch.empty(rank,width,dtype=torch.float32))
        self.B=nn.Parameter(torch.empty(width,rank,dtype=torch.float32))
        self.g=nn.Parameter(torch.zeros(width,dtype=torch.float32))
        self.b=nn.Parameter(torch.zeros((),dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        nn.init.normal_(self.B,mean=0,std=.01)
    @staticmethod
    def norm(x):
        x=x.float()
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)
    def transition(self,h,u,m=None):
        # Memory is optional L01 interface only; no table or memory parameters.
        feature=self.norm(u if m is None else u+m.to(u.dtype))
        delta=F.linear(F.linear(feature,self.A),self.B)
        limit=.1*torch.linalg.vector_norm(h.float(),dim=-1,keepdim=True)
        delta=delta*torch.minimum(torch.ones_like(limit),limit/torch.linalg.vector_norm(delta,dim=-1,keepdim=True).clamp_min(1e-12))
        return (h.float()+.125*(u.float()-h.float())+delta).to(h.dtype)
    def gate(self,u):
        return .5*torch.tanh(self.norm(u)@self.g+self.b).unsqueeze(-1)
    def forward_from_first(self,h,u,visit,*,enabled,memory=None):
        if not enabled:return u
        # Enabled training MUST evaluate candidate even when gate==0.
        v=visit(self.transition(h,u,memory),1)
        return (u.float()+self.gate(u)*(v.float()-u.float())).to(u.dtype)
    def forward(self,h,visit,*,enabled,memory=None):
        u=visit(h,0)
        return self.forward_from_first(h,u,visit,enabled=enabled,memory=memory)
