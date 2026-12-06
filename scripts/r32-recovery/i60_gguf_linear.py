"""Frozen GGUF K-block weights with differentiable input path; no dense weight retention.
The decoder represents the *stored* weight, not ggml's quantized activation/matmul rounding.
"""
import torch
from torch import nn
import torch.nn.functional as F
BLOCK={'Q4_K':144,'Q6_K':210}
def decode(packed,kind,dtype=torch.float16):
 assert kind in BLOCK and packed.dtype==torch.uint8 and packed.is_contiguous()
 assert packed.ndim==2 and packed.shape[1]%BLOCK[kind]==0
 out=packed.shape[0];b=packed.reshape(-1,BLOCK[kind]);n=b.shape[0]
 def half(x):return x.contiguous().view(torch.float16).float()
 if kind=='Q4_K':
  d=half(b[:,:2]);dm=half(b[:,2:4]);s=b[:,4:16];a,m,c=s[:,:4],s[:,4:8],s[:,8:]
  sc=torch.cat((a&63,(c&15)|((a>>2)&48)),dim=1).float()
  mn=torch.cat((m&63,(c>>4)|((m>>2)&48)),dim=1).float()
  q=b[:,16:].reshape(n,4,1,32)
  q=torch.cat((q&15,q>>4),dim=2).reshape(n,8,32).float()
  w=(d*sc).unsqueeze(-1)*q-(dm*mn).unsqueeze(-1)
 else:
  ql=b[:,:128].reshape(n,2,1,64);ql=torch.cat((ql&15,ql>>4),dim=2).reshape(n,8,32)
  qh=b[:,128:192].reshape(n,2,1,32);qh=torch.cat(tuple((qh>>i)&3 for i in (0,2,4,6)),dim=2).reshape(n,8,32)
  q=(ql|(qh<<4)).to(torch.int16)-32
  sc=b[:,192:208].contiguous().view(torch.int8).float()
  w=(half(b[:,208:])*sc).unsqueeze(-1)*q.reshape(n,16,16).float()
 return w.reshape(out,-1).to(dtype)
class FrozenLinearFn(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,packed,kind):
  assert x.device==packed.device and x.dtype in (torch.float16,torch.float32)
  assert x.shape[-1]==packed.shape[1]//BLOCK[kind]*256
  ctx.save_for_backward(packed);ctx.kind=kind
  return F.linear(x,decode(packed,kind,x.dtype))
 @staticmethod
 def backward(ctx,g):
  packed,=ctx.saved_tensors
  # Reconstruct only the active expert, never retain dense weights across layers.
  return g@decode(packed,ctx.kind,g.dtype),None,None
class FrozenLinear(nn.Module):
 def __init__(self,packed,kind):
  super().__init__();assert kind in BLOCK and packed.ndim==2 and packed.dtype==torch.uint8 and packed.shape[1]%BLOCK[kind]==0
  self.register_buffer('packed',packed.contiguous());self.kind=kind
 def forward(self,x):return FrozenLinearFn.apply(x,self.packed,self.kind)
