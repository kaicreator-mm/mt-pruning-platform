"""Fixed two-visit window, external frozen physical model, preactivation only.
Observations cover the loop window (not every layer of the model). Full-prefix
execution, no persistent KV or dynamic depth. No GPU/model dispatch authority.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from expert_tied_block import ExpertTiedBlock

class LoopWindow(nn.Module):
    def __init__(self,window,axis,rank=4,*,seed=0):
        super().__init__()
        if tuple(window) not in ((3,3),(15,18)):raise ValueError('prepared window')
        self.window=tuple(window)
        self.adapters=nn.ModuleDict({str(i):ExpertTiedBlock(axis,rank,seed=seed+i) for i in range(self.window[0],self.window[1]+1)})

    def schedule(self,repeat=True):
        lo,hi=self.window
        first=[(i,0) for i in range(48)]
        return first[:hi+1]+([(i,1) for i in range(lo,hi+1)] if repeat else [])+first[hi+1:]

    def forward(self,model,x,*,repeat=True,specialize=True,observe=None,bridge=None,checkpoint_grad=False):
        """Bridge=None is plain repeat, not an L01-equivalent control.

        For L01 recurrence, supply its externally owned, exact WindowAdapter.
        Its state and optimization policy must be pinned by actual JIT.
        """
        if len(model.blocks)!=48 or len({id(b) for b in model.blocks})!=48 or any(p.requires_grad for p in model.parameters()):raise ValueError('48 distinct frozen physical blocks')
        if x.ndim!=3 or x.shape[-1]!=2048 or x.shape[1]<1:raise ValueError('input shape')
        if type(checkpoint_grad) is not bool or (checkpoint_grad and (not torch.is_grad_enabled() or observe is not None)):
            raise ValueError("checkpoint gradient policy")
        calls=[]
        def block(x,layer,visit):
            calls.append((layer,visit));base=model.blocks[layer]
            if str(layer) not in self.adapters:
                return checkpoint(base,x,use_reentrant=False) if checkpoint_grad else base(x)
            def witness(kind,observed_visit,*payload):
                if observed_visit!=visit:raise ValueError('logical visit mismatch')
                observe(layer,visit,kind,*payload)
            kv=None if observe is None else lambda v,*p:witness('kv',v,*p)
            route=None if observe is None else lambda v,*p:witness('route',v,*p)
            adapter=self.adapters[str(layer)]
            if checkpoint_grad:
                # Bind per-call identities; backward recomputation does not append observations.
                return checkpoint(lambda t:adapter(base,t,visit=visit,enabled=specialize),x,use_reentrant=False)
            return adapter(base,x,visit=visit,enabled=specialize,observe_kv=kv,observe_route=route)
        if bridge is None:
            for layer,visit in self.schedule(repeat):x=block(x,layer,visit)
        else:
            lo,hi=self.window
            for layer in range(lo):x=block(x,layer,0)
            h=x
            def visit(t,j):
                for layer in range(lo,hi+1):t=block(t,layer,j)
                return t
            u=visit(h,0)
            x,_=bridge.branch(h,u,visit,'sequential_shared_block',repeat)
            for layer in range(hi+1,48):x=block(x,layer,0)
        if calls!=self.schedule(repeat):raise ValueError('unexpected visit sequence')
        return model.norm(x)
