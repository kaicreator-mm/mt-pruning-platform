"""R38-R1 single accepted L15 layout. Internal causal token memory."""
import torch
from torch import nn
from torch.nn import functional as F

class EngramLite(nn.Module):
    rows=81920
    dim=32
    width=2048
    def __init__(self):
        super().__init__()
        # F32 training weights, explicitly converted to FP16 for deployment.
        # One learned memory table, no externally retrieved target strings.
        self.table=nn.Embedding(self.rows,self.dim)
        nn.init.normal_(self.table.weight,mean=0,std=.02)
        self.key=nn.Linear(128,128,bias=False)
        self.value=nn.Linear(128,self.width,bias=False)
        self.query=nn.Linear(self.width,128,bias=False)
        self.g=nn.Parameter(torch.zeros(self.width))
        self.b=nn.Parameter(torch.zeros(()))
    @staticmethod
    def norm(h):
        h=h.float()
        return h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-5)
    def candidate(self,h,lookup):
        # lookup is lazy, so disabled inference cannot even hash the prefix.
        ids,mask=lookup()
        if ids.shape!=(*h.shape[:-1],4) or mask.shape!=ids.shape or mask.dtype!=torch.bool:
            raise ValueError("lookup shape or mask")
        if ids.dtype!=torch.long or ids.min()<0 or ids.max()>=self.rows:
            raise ValueError("invalid index")
        parts=self.table(ids)*mask.unsqueeze(-1)
        z=parts.flatten(-2)
        q=F.normalize(self.query(self.norm(h)),dim=-1,eps=1e-6)
        k=F.normalize(self.key(z),dim=-1,eps=1e-6)
        conf=torch.sigmoid(4*(q*k).sum(-1,keepdim=True))
        supported=mask.any(-1,keepdim=True)
        return self.value(z)*conf*supported
    def forward(self,h,lookup,*,enabled):
        if not enabled:return h
        residual=self.candidate(h,lookup)
        # Exact zero at init but candidate is nonzero; first step learns gate.
        gate=.5*torch.tanh(self.norm(h)@self.g+self.b).unsqueeze(-1)
        return (h.float()+gate*residual).to(h.dtype)
    def asset_bytes(self):
        return {'table_fp16':self.table.weight.numel()*2,
                'projection_and_gate_f32':sum(p.numel()*4 for n,p in self.named_parameters() if n!='table.weight')}
