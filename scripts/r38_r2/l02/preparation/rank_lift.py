"""CPU-only preparation for future rank-axis experiment; no real checkpoint I/O."""
import math
import torch


def lift_adapter_state(state, target_rank, *, seed):
    """Expand rank without changing the mathematical initial adapter function.

    New A rows are initialized, new B columns are zero. Existing parameters
    are copied, including the trained gate. No optimizer state is transferred.
    Only CPU float32 L01 adapter tensors are supported. Actual experiment
    admission and numerical parity on the chosen checkpoint remain separate.
    """
    if set(state) != {'A', 'B', 'g', 'b'}:
        raise ValueError('adapter state keys')
    a,b,g,bias = (state[k] for k in ('A','B','g','b'))
    if any(not isinstance(t,torch.Tensor) or t.device.type!='cpu' or t.dtype!=torch.float32 or not torch.isfinite(t).all() for t in (a,b,g,bias)):
        raise ValueError('finite CPU float32 required')
    if a.ndim!=2:
        raise ValueError('A shape')
    rank,width=a.shape
    if rank not in (4,16,32,64) or target_rank not in (4,16,32,64) or target_rank<rank or width<1:
        raise ValueError('rank axis')
    if b.shape!=(width,rank) or g.shape!=(width,) or bias.shape!=():
        raise ValueError('adapter shapes')
    with torch.no_grad():
        new_a=torch.empty((target_rank,width),dtype=torch.float32)
        new_b=torch.zeros((width,target_rank),dtype=torch.float32)
        new_a[:rank].copy_(a);new_b[:,:rank].copy_(b)
        if target_rank>rank:
            rng=torch.Generator(device='cpu').manual_seed(seed)
            new_a[rank:].uniform_(-1/math.sqrt(width),1/math.sqrt(width),generator=rng)
        return {'A':new_a,'B':new_b,'g':g.detach().clone(),'b':bias.detach().clone()}
