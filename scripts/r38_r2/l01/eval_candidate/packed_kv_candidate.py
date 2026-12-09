"""Candidate packed greedy KV path; never imported by the active trainer.
Qualification requires real per-arm packed/full-prefix numerical and token parity.
No change to native runtime, weights, precision, routing or decoder.
"""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class Geometry:
    q_heads: int = 32
    kv_heads: int = 4
    dim: int = 128
    rope_base: float = 11158840.0


def rotate(x,c,s):
    a,b=x.chunk(2,-1)
    return x*c+torch.cat((-b,a),-1)*s


def cached_block(block,x,old,offset,geom):
    b,n,_=x.shape; d=geom.dim; qh=geom.q_heads; kh=geom.kv_heads
    assert b==1 and n>0 and qh%kh==0 and d%2==0
    y=block.n1(x)
    q=block.qn(block.q(y).reshape(b,n,qh,d).transpose(1,2))
    k=block.kn(block.k(y).reshape(b,n,kh,d).transpose(1,2))
    v=block.v(y).reshape(b,n,kh,d).transpose(1,2)
    inv=1./(geom.rope_base**(torch.arange(0,d,2,device=x.device,dtype=torch.float32)/d))
    pos=torch.arange(offset,offset+n,device=x.device,dtype=torch.float32)[:,None]
    t=pos*inv;emb=torch.cat((t,t),-1);c=emb.cos().to(x.dtype);s=emb.sin().to(x.dtype)
    q=rotate(q,c,s);k=rotate(k,c,s)
    if old is not None:
        ok,ov=old
        assert ok.shape==ov.shape==(b,kh,offset,d)
        assert ok.dtype==k.dtype and ov.dtype==v.dtype
        k=torch.cat((ok,k),dim=2);v=torch.cat((ov,v),dim=2)
    else:assert offset==0
    # Preserve the original compact GQA KV layout; expand only for attention.
    kr=k.repeat_interleave(qh//kh,dim=1);vr=v.repeat_interleave(qh//kh,dim=1)
    a=q@kr.transpose(-2,-1)*d**-0.5
    mask=torch.arange(offset+n,device=x.device)[None,:]>torch.arange(offset,offset+n,device=x.device)[:,None]
    a=a.masked_fill(mask,float('-inf'))
    z=(a.softmax(-1,dtype=torch.float32).to(x.dtype)@vr).transpose(1,2).contiguous().reshape(b,n,qh*d)
    x=x+block.o(z)
    return x+block.mlp(block.n2(x)),(k,v)


class PackedKVSession:
    """One immutable arm/adapter session; distinct cache for each logical visit.
    Call reset before changing model/adapter or starting an unrelated sequence.
    Only inference; cache commits atomically after a complete successful chunk.
    """
    def __init__(self,model,adapter,arm,*,enabled=True,geom=Geometry(),max_context=2048):
        self.model=model;self.adapter=adapter;self.window=tuple(arm['window']) if arm['window'] is not None else None
        self.mode=arm['mode'];self.enabled=enabled;self.geom=geom;self.max_context=max_context
        self.reset()
    def reset(self):
        self.offset=0;self.cache={}
    def rewind(self,n):
        if not 0<=n<=self.offset:raise ValueError('invalid rewind')
        if n==0:self.reset();return
        self.cache={key:(k[:,:,:n,:].contiguous(),v[:,:,:n,:].contiguous()) for key,(k,v) in self.cache.items()}
        self.offset=n
    @torch.no_grad()
    def append(self,embedding,observe=None):
        b,n,w=embedding.shape
        if b!=1 or n<1 or self.offset+n>self.max_context:raise ValueError('invalid context')
        staged={};calls=[]
        def block(h,l,visit):
            key=(l,visit)
            assert key not in staged
            calls.append(key)
            h,staged[key]=cached_block(self.model.blocks[l],h,self.cache.get(key),self.offset,self.geom)
            return h
        h=embedding
        if self.window is None:
            for l in range(48):h=block(h,l,0)
        else:
            first,last=self.window
            for l in range(first):h=block(h,l,0)
            def visit(x,j):
                for l in range(first,last+1):x=block(x,l,j)
                return x
            u=visit(h,0)
            h,_=self.adapter.branch(h,u,visit,self.mode,self.enabled)
            for l in range(last+1,48):h=block(h,l,0)
        y=self.model.norm(h)
        if self.offset and set(staged)!=set(self.cache):raise ValueError('logical visit set changed')
        if not torch.isfinite(y).all():raise ValueError('nonfinite hidden')
        self.cache=staged;self.offset+=n
        if observe is not None:
            observe['logical_visits']=calls;observe['processed_tokens']=n
            observe['routed_expert_calls']=8*n*sum(l!=0 for l,_ in calls)
            observe['kv_bytes']=sum(k.numel()*k.element_size()+v.numel()*v.element_size() for k,v in staged.values())
        return y
