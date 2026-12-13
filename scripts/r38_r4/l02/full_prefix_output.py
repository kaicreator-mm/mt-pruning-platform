"""L02 explicit full-prefix attention output path, no global hooks or mutable visit counters."""
import torch
from torch.utils.checkpoint import checkpoint


def adapted_block(block, x, adapter, rot):
    """Mirror pinned i61 Block.forward; add only a post-o, pre-residual adapter."""
    b,n,w=x.shape
    if w!=2048 or n<1: raise ValueError('block geometry')
    y=block.n1(x)
    q=block.qn(block.q(y).reshape(b,n,32,128).transpose(1,2))
    k=block.kn(block.k(y).reshape(b,n,4,128).transpose(1,2))
    v=block.v(y).reshape(b,n,4,128).transpose(1,2)
    inv=1./(11158840.0**(torch.arange(0,128,2,device=x.device,dtype=torch.float32)/128))
    t=torch.arange(n,device=x.device,dtype=torch.float32)[:,None]*inv
    emb=torch.cat((t,t),-1)
    c=emb.cos().to(x.dtype);s=emb.sin().to(x.dtype)
    q=rot(q,c,s);k=rot(k,c,s).repeat_interleave(8,dim=1);v=v.repeat_interleave(8,dim=1)
    a=q@k.transpose(-2,-1)*128**-0.5
    a=a.masked_fill(torch.ones((n,n),device=x.device,dtype=torch.bool).triu(1),float('-inf'))
    z=(a.softmax(-1,dtype=torch.float32).to(x.dtype)@v).transpose(1,2).contiguous().reshape(b,n,-1)
    projected=block.o(z)
    if projected.shape!=x.shape or projected.dtype!=x.dtype or projected.device!=x.device:
        raise ValueError('attention output geometry')
    x=x+adapter(projected)
    return x+block.mlp(block.n2(x))


def run_blocks(blocks, x, adapter, rot, *, layer, repeat, training):
    """Exactly one selected visit, repeated arm revisits only the selected block.
    All nonselected blocks use the original forward. Checkpoint closures are
    bound per visit, so backward replay does not change visit policy.
    """
    if len(blocks)!=48 or type(layer) is not int or not 0<=layer<48:
        raise ValueError('model geometry or layer')
    if type(repeat) is not bool or type(training) is not bool:
        raise ValueError('fixed arm policy')
    def apply(block, value, selected):
        def f(z):
            return adapted_block(block,z,adapter,rot) if selected else block(z)
        return checkpoint(f,value,use_reentrant=False) if training else f(value)
    for i,block in enumerate(blocks):
        x=apply(block,x,i==layer and not repeat)
        if i==layer and repeat: x=apply(block,x,True)
    return x
