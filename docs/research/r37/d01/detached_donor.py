"""D01 proposed online detached single-layer donor. CPU only provider.
Not integrated into training; no GPU or data access on import."""
import hashlib
import math

class Withdrawal:
    """Immutable per-update coefficient; checkpoint recomputation captures same object."""
    def __init__(self, updates, start=0.5):
        if not isinstance(updates,int) or updates<4 or updates>64 or not 0<start<=0.5:
            raise ValueError("invalid proposed schedule")
        self.updates=updates
        self.start=float(start)
        self.pure=math.ceil(updates/4)
        self.active=updates-self.pure
    def at(self,step):
        if not isinstance(step,int) or not 0<=step<self.updates:
            raise ValueError("invalid step")
        return self.start*(self.active-step)/self.active if step<self.active else 0.0

def payload_bound(hidden=2048, width=768, experts=128, chunk=16):
    """Analytic working-set components, not measured host memory or wall-time cap."""
    if min(hidden,width,experts,chunk)<=0:raise ValueError("invalid geometry")
    matrix=hidden*width
    return dict(one_expert_f32_bytes=3*matrix*4,
                layer_max_q6_payload_bytes=3*matrix*experts*210//256,
                router_bias_f32_bytes=experts*(hidden+1)*4,
                chunk_input_output_f32_bytes=2*chunk*hidden*4,
                per_expert_token_mac=3*matrix,
                max_donor_expert_calls_per_token=8)

class NumpyDonor:
    """Provider reads original teacher router and one expert triple at a time.
    Fixed layer 15 in production; tests may inject smaller geometry.
    Stable original-ID tie breaking, teacher Top8 weights, no renorm of deleted part.
    """
    def __init__(self, router, bias, kept, load_expert, top=8, chunk=16):
        import numpy as np
        self.router=np.asarray(router,dtype=np.float32)
        self.bias=np.asarray(bias,dtype=np.float32)
        self.kept=frozenset(kept)
        self.load_expert=load_expert
        self.top=top;self.chunk=chunk
        e,h=self.router.shape
        if self.bias.shape!=(e,) or len(self.kept)==0 or not self.kept<=set(range(e)) or not 1<=top<=e or chunk<1:
            raise ValueError("bad routing geometry")
        if not np.isfinite(self.router).all() or not np.isfinite(self.bias).all():raise ValueError("nonfinite router")
    def __call__(self,h):
        import numpy as np
        x=np.asarray(h,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=self.router.shape[1] or not np.isfinite(x).all():raise ValueError("bad current state")
        out=np.zeros_like(x)
        for start in range(0,len(x),self.chunk):
            v=x[start:start+self.chunk]
            p=1/(1+np.exp(-np.clip(v@self.router.T,-80,80)))
            ids=np.argsort(-(p+self.bias),axis=1,kind='stable')[:,:self.top]
            w=np.take_along_axis(p,ids,axis=1)
            w=w/w.sum(1,keepdims=True)*2.826
            for e in sorted(set(ids.ravel())-self.kept):
                rows,slots=np.where(ids==e)
                g,u,d=self.load_expert(int(e))
                a=v[rows]@g.T
                z=((a/(1+np.exp(-np.clip(a,-80,80))))*(v[rows]@u.T))@d.T
                out[start+rows]+=z*w[rows,slots,None]
                del g,u,d,a,z
        if not np.isfinite(out).all():raise ValueError("nonfinite donor")
        return out

def add_detached_donor(student_routed, current_h, provider, alpha):
    """Call at routed FFN sum, BEFORE shared output; teacher branch has no gradient.
    Capture alpha by value in checkpoint closure; never change step inside forward.
    At alpha=0 return exact student tensor without calling provider.
    """
    import torch
    if not math.isfinite(alpha) or not 0<=alpha<=0.5:raise ValueError("bad alpha")
    if student_routed.shape!=current_h.shape:raise ValueError("shape mismatch")
    if alpha==0:return student_routed
    with torch.no_grad():
        x=current_h.detach().to(device='cpu',dtype=torch.float32).contiguous()
        d=provider(x.reshape(-1,x.shape[-1]).numpy())
        t=torch.from_numpy(d).reshape(current_h.shape).to(device=student_routed.device,dtype=student_routed.dtype)
    return student_routed+alpha*t

def open_teacher_layer(reader, mask, *, teacher_sha256, verified_sha256, layer=15, chunk=16):
    """Requires caller's full SHA-256 verification of the frozen GGUF.
    No duplicate full-model load, only mmap and requested expert dequantization.
    """
    import numpy as np
    import gguf
    if layer!=15 or teacher_sha256!='5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619' or verified_sha256!=teacher_sha256:
        raise ValueError("wrong teacher/layer")
    kept=mask[str(layer)]
    if len(kept)!=64 or len(set(kept))!=64 or not set(kept)<=set(range(128)):raise ValueError("bad mask")
    ts={t.name:t for t in reader.tensors}
    prefix=f'blk.{layer}.'
    def raw(name,i=None):
        t=ts[prefix+name]
        v=t.data if i is None else t.data[i]
        z=gguf.quants.dequantize(v,t.tensor_type).astype(np.float32,copy=False)
        if not np.isfinite(z).all():raise ValueError("nonfinite teacher weight")
        return z
    router=raw('ffn_gate_inp.weight');bias=raw('exp_probs_b')
    if router.shape!=(128,2048) or bias.shape!=(128,):raise ValueError("teacher geometry")
    def expert(i):
        g,u,d=[raw(f'ffn_{s}_exps.weight',i) for s in ('gate','up','down')]
        if g.shape!=u.shape or g.shape!=(768,2048) or d.shape!=(2048,768):raise ValueError("expert geometry")
        return g,u,d
    return NumpyDonor(router,bias,kept,expert,top=8,chunk=chunk)
