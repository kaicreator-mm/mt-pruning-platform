"""I61 weight-consistent explicit HYV3 research forward, using actual GGUF payloads.
No training or claim of ggml operation-level equivalence. Packed expert banks,
embedding and output remain quantized; decode only active expert / requested rows.
"""
import torch, numpy as np, math
from torch import nn
import torch.nn.functional as F
from i60_gguf_linear import FrozenLinear,decode
from torch.utils.checkpoint import checkpoint
class Store:
 def __init__(self,tensors,device='cuda'):
  self.tensors={t.name:t for t in tensors};self.used=set();self.device=device;self.bytes=0
 def get(self,name,kind,shape):
  assert name not in self.used,name
  t=self.tensors[name];assert t.tensor_type.name in kind and tuple(map(int,t.shape))[::-1]==shape,(name,t.shape,shape)
  a=np.array(t.data,copy=True);self.used.add(name);self.bytes+=a.nbytes
  z=torch.from_numpy(a).to(self.device)
  assert (z.dtype==torch.uint8 if t.tensor_type.name in ('Q4_K','Q6_K') else z.dtype=={'F16':torch.float16,'F32':torch.float32}[t.tensor_type.name])
  return z,t.tensor_type.name
class Dense(nn.Module):
 def __init__(self,store,name,shape,adapt=False):
  super().__init__();w,_=store.get(name,('F16',),shape);self.register_buffer('weight',w);self.adapt=adapt
  if adapt:
   self.A=nn.Parameter(torch.empty(8,shape[1],device=w.device,dtype=torch.float32));nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
   self.B=nn.Parameter(torch.zeros(shape[0],8,device=w.device,dtype=torch.float32))
 def forward(self,x):
  z=F.linear(x,self.weight)
  if self.adapt:z=z+(F.linear(F.linear(x.float(),self.A),self.B)*2.).to(z.dtype)
  return z
class Norm(nn.Module):
 def __init__(self,store,name,n):
  super().__init__();w,_=store.get(name,('F32',),(n,));self.register_buffer('weight',w)
 def forward(self,x):
  z=x.float();return (z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-5)*self.weight).to(x.dtype)
class DenseMLP(nn.Module):
 def __init__(self,store,p,mid,shared,adapt):
  super().__init__();suffix='_shexp' if shared else ''
  self.gate=Dense(store,p+'ffn_gate'+suffix+'.weight',(mid,2048),adapt)
  self.up=Dense(store,p+'ffn_up'+suffix+'.weight',(mid,2048),adapt)
  self.down=Dense(store,p+'ffn_down'+suffix+'.weight',(2048,mid),adapt)
 def forward(self,x):return self.down(F.silu(self.gate(x))*self.up(x))
class Bank(nn.Module):
 def __init__(self,store,p,op,shape):
  super().__init__();b,k=store.get(p+'ffn_'+op+'_exps.weight',('Q4_K','Q6_K'),(64,*shape));self.kind=k
  # One packed bank, tensor views used in autograd, no extra weight copy.
  self.register_buffer('packed',b.contiguous())
 def forward(self,x,i):
  from i60_gguf_linear import FrozenLinearFn
  return FrozenLinearFn.apply(x,self.packed[i],self.kind)
class MoE(nn.Module):
 def __init__(self,store,p,adapt):
  super().__init__();r,_=store.get(p+'ffn_gate_inp.weight',('F32',),(64,2048));b,_=store.get(p+'exp_probs_b',('F32',),(64,))
  self.register_buffer('router',r);self.register_buffer('bias',b)
  self.gate=Bank(store,p,'gate',(768,2048));self.up=Bank(store,p,'up',(768,2048));self.down=Bank(store,p,'down',(2048,768))
  self.shared=DenseMLP(store,p,768,True,adapt)
 def forward(self,x):
  shape=x.shape;v=x.reshape(-1,2048);p=F.linear(v.float(),self.router).sigmoid();ids=(p+self.bias).topk(8,dim=-1,sorted=False).indices
  weights=p.gather(1,ids);weights=weights/(weights.sum(-1,keepdim=True)+1e-20)*2.826
  z=torch.zeros_like(v)
  for i in ids.unique().tolist():
   row,slot=torch.where(ids==i);u=v[row];y=self.down(F.silu(self.gate(u,i))*self.up(u,i),i)
   z.index_add_(0,row,(y*weights[row,slot,None]).to(v.dtype))
  return (z+self.shared(v)).reshape(shape)
def rot(x,c,s):
 a,b=x.chunk(2,-1);return x*c+torch.cat((-b,a),-1)*s
class Block(nn.Module):
 def __init__(self,store,l,adapt):
  super().__init__();p=f'blk.{l}.'
  self.n1=Norm(store,p+'attn_norm.weight',2048);self.n2=Norm(store,p+'ffn_norm.weight',2048)
  self.q=Dense(store,p+'attn_q.weight',(4096,2048),adapt);self.k=Dense(store,p+'attn_k.weight',(512,2048),adapt)
  self.v=Dense(store,p+'attn_v.weight',(512,2048),adapt);self.o=Dense(store,p+'attn_output.weight',(2048,4096),adapt)
  self.qn=Norm(store,p+'attn_q_norm.weight',128);self.kn=Norm(store,p+'attn_k_norm.weight',128)
  self.mlp=MoE(store,p,adapt) if l else DenseMLP(store,p,6912,False,adapt)
 def forward(self,x):
  b,n,_=x.shape;y=self.n1(x);q=self.qn(self.q(y).reshape(b,n,32,128).transpose(1,2));k=self.kn(self.k(y).reshape(b,n,4,128).transpose(1,2));v=self.v(y).reshape(b,n,4,128).transpose(1,2)
  inv=1./(11158840.0**(torch.arange(0,128,2,device=x.device,dtype=torch.float32)/128));t=torch.arange(n,device=x.device,dtype=torch.float32)[:,None]*inv;emb=torch.cat((t,t),-1)
  c=emb.cos().to(x.dtype);s=emb.sin().to(x.dtype);q=rot(q,c,s);k=rot(k,c,s).repeat_interleave(8,dim=1);v=v.repeat_interleave(8,dim=1)
  a=q@k.transpose(-2,-1)*128**-0.5;a=a.masked_fill(torch.ones((n,n),device=x.device,dtype=torch.bool).triu(1),float('-inf'));z=(a.softmax(-1,dtype=torch.float32).to(x.dtype)@v).transpose(1,2).contiguous().reshape(b,n,-1)
  x=x+self.o(z);return x+self.mlp(self.n2(x))
class Model(nn.Module):
 def __init__(self,store,adapt=False):
  super().__init__();e,k=store.get('token_embd.weight',('Q4_K',),(120832,2048));self.register_buffer('emb',e);self.emb_kind=k
  self.blocks=nn.ModuleList()
  for l in range(48):
   self.blocks.append(Block(store,l,adapt))
   if l%8==0 or l==47:print('LOAD',l,torch.cuda.memory_allocated()/2**20,flush=True)
  self.norm=Norm(store,'output_norm.weight',2048)
  h,k=store.get('output.weight',('Q6_K',),(120832,2048));self.register_buffer('head',h);self.head_kind=k
  assert len(store.used)==766 and store.used==set(store.tensors)
 def hidden(self,t,grad=False):
  shape=t.shape;packed=self.emb[t.reshape(-1)].contiguous();x=decode(packed,self.emb_kind).reshape(*shape,2048)
  if grad:x=x.detach().requires_grad_(True)
  for layer in self.blocks:x=checkpoint(layer,x,use_reentrant=False) if grad else layer(x)
  return self.norm(x)
 def logits(self,x,chunk=4096):
  from i60_gguf_linear import FrozenLinearFn
  # Chunk output projection; only one dense 4096x2048 weight temporary at a time.
  return torch.cat([FrozenLinearFn.apply(x,self.head[i:i+chunk],self.head_kind).float() for i in range(0,120832,chunk)],-1)
 def forward(self,t,last_only=True,grad=False):
  x=self.hidden(t,grad)
  return self.logits(x[:,-1:] if last_only else x)
