"""Fixed two-visit window, external frozen physical model, preactivation only.
Observations cover the loop window (not every layer of the model). Full-prefix
execution, no persistent KV or dynamic depth. No GPU/model dispatch authority.
"""
import torch
from torch import nn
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

    def forward(self,model,x,*,repeat=True,specialize=True,observe=None):
        if len(model.blocks)!=48 or len({id(b) for b in model.blocks})!=48 or any(p.requires_grad for p in model.parameters()):raise ValueError('48 distinct frozen physical blocks')
        if x.ndim!=3 or x.shape[-1]!=2048 or x.shape[1]<1:raise ValueError('input shape')
        for layer,visit in self.schedule(repeat):
            base=model.blocks[layer]
            if str(layer) not in self.adapters:
                x=base(x);continue
            def witness(kind,observed_visit,*payload):
                if observed_visit!=visit:raise ValueError('logical visit mismatch')
                observe(layer,visit,kind,*payload)
            kv=None if observe is None else lambda v,*p:witness('kv',v,*p)
            route=None if observe is None else lambda v,*p:witness('route',v,*p)
            x=self.adapters[str(layer)](base,x,visit=visit,enabled=specialize,observe_kv=kv,observe_route=route)
        return model.norm(x)
