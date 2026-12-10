"""CPU incremental reference for the loop window only; not a native KV runtime."""
import torch
from expert_tied_block import frozen_route
from visit_attention import VisitAttention
from visit_router import moe_visit


class CachedWindow:
    """Fixed two-visit, single-request, inference-only cache.

    Pre/post-window blocks must be separately cached by a future full model driver.
    All slots commit atomically per chunk; reset/rewind never retain future tokens.
    Trusted single writer, no persistent serialization or training support.
    """
    def __init__(self,window,model,bridge,*,max_tokens=2048,repeat=True,specialize=True):
        if type(max_tokens) is not int or not 1<=max_tokens<=2048:raise ValueError('context limit')
        if type(repeat) is not bool or type(specialize) is not bool:raise ValueError('fixed policy')
        if len(model.blocks)!=48 or len({id(b) for b in model.blocks})!=48 or any(p.requires_grad for p in model.parameters()):raise ValueError('48 distinct frozen blocks')
        self.window=window;self.model=model;self.bridge=bridge
        self.max_tokens=max_tokens;self.repeat=repeat;self.specialize=specialize
        self.lo,self.hi=window.window
        self.slots={(l,v) for l in range(self.lo,self.hi+1) for v in range(2 if repeat else 1)}
        self.position=0;self.kv={};self._binding=self.binding()

    def binding(self):
        modules=(self.window,self.model,self.bridge)
        return (self.repeat,self.specialize,self.window.window,tuple(id(b) for b in self.model.blocks),tuple((id(m),tuple((n,id(t),t.data_ptr(),t._version,tuple(t.shape),t.dtype,t.device) for n,t in list(m.named_parameters())+list(m.named_buffers()))) for m in modules))

    def reset(self):
        self.kv={};self.position=0;self._binding=self.binding()

    def rewind(self,position):
        if self.binding()!=self._binding:raise ValueError('cache binding drift')
        if type(position) is not int or not 0<=position<=self.position:raise ValueError('rewind position')
        self.kv={k:(a[:,:,:position].clone(),b[:,:,:position].clone()) for k,(a,b) in self.kv.items()} if position else {}
        self.position=position

    @torch.no_grad()
    def append(self,x):
        if self.binding()!=self._binding:raise ValueError('cache binding drift')
        if x.ndim!=3 or x.shape[0]!=1 or x.shape[2]!=2048 or x.shape[1]<1 or self.position+x.shape[1]>self.max_tokens or not torch.isfinite(x).all():raise ValueError('chunk geometry or context')
        if set(self.kv)!=(self.slots if self.position else set()):raise ValueError('incomplete prefix slots')
        start=self.position;n=x.shape[1];staged={}
        def attention(layer,visit,block,a,t,active):
            def norm(name,z):return a.norm(block,name,z,visit=visit) if active and a.norm is not None else getattr(block,name)(z)
            def project(name,z):
                if a.attention is None:return VisitAttention.project(a,block,name,z,visit=visit,enabled=False)
                return a.attention.project(block,name,z,visit=visit,enabled=active)
            y=norm('n1',t)
            q=norm('qn',project('q',y).reshape(1,n,32,128).transpose(1,2));k=norm('kn',project('k',y).reshape(1,n,4,128).transpose(1,2));v=project('v',y).reshape(1,n,4,128).transpose(1,2)
            inv=1./(11158840.0**(torch.arange(0,128,2,device=t.device,dtype=torch.float32)/128));p=torch.arange(start,start+n,device=t.device,dtype=torch.float32)[:,None]*inv;emb=torch.cat((p,p),-1)
            c=emb.cos().to(t.dtype);s=emb.sin().to(t.dtype)
            def rot(z):
                u,w=z.chunk(2,-1);return z*c+torch.cat((-w,u),-1)*s
            q=rot(q);k=rot(k);key=(layer,visit)
            if key not in self.slots or key in staged:raise ValueError('logical slot identity')
            if start:
                pk,pv=self.kv[key]
                if pk.shape!=(1,4,start,128) or pv.shape!=pk.shape or pk.dtype!=k.dtype or pv.dtype!=v.dtype or pk.device!=k.device or pv.device!=v.device:raise ValueError('cache prefix geometry')
                k=torch.cat((pk,k),dim=2);v=torch.cat((pv,v),dim=2)
            staged[key]=(k.detach().clone(),v.detach().clone())
            scores=q@k.repeat_interleave(8,dim=1).transpose(-2,-1)*128**-.5
            mask=torch.arange(start+n,device=t.device)[None,:]>torch.arange(start,start+n,device=t.device)[:,None]
            scores=scores.masked_fill(mask,float('-inf'))
            z=(scores.softmax(-1,dtype=torch.float32).to(t.dtype)@v.repeat_interleave(8,dim=1)).transpose(1,2).contiguous().reshape(1,n,-1)
            return t+project('o',z)
        def visit(t,j):
            for l in range(self.lo,self.hi+1):
                b=self.model.blocks[l];a=self.window.adapters[str(l)];active=j==1 and self.specialize and a.axis!='control'
                z=attention(l,j,b,a,t,active)
                y=a.norm(b,'n2',z,visit=j) if active and a.norm is not None else b.n2(z)
                if active and a.router is not None:t=z+moe_visit(b.mlp,y,a.router,visit=j)
                else:t=z+moe_visit(b.mlp,y,frozen_route,visit=j,enabled=False)
            return t
        u=visit(x,0);out,_=self.bridge.branch(x,u,visit,'sequential_shared_block',self.repeat)
        if set(staged)!=self.slots or not torch.isfinite(out).all() or any(not torch.isfinite(t).all() for pair in staged.values() for t in pair):raise ValueError('invalid staged chunk')
        self.kv=staged;self.position+=n
        return out
