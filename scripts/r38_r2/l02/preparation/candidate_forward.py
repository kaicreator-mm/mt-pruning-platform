"""L02 prepared full-prefix model interface. No model loading or dispatch."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from rank_lift import lift_adapter_state
from depth_extension import DepthExtension
from state_gate import StateGateExtension


class Candidate(nn.Module):
    def __init__(self, adapter_factory, state, *, axis, rank=4, visits=2, seed=0):
        super().__init__()
        if axis not in ('control', 'rank', 'depth', 'state'):
            raise ValueError('unqualified axis (gate bias is redundant)')
        if state['A'].shape[0] != 4 or rank not in (4,16,32,64) or visits not in (2,3,4):
            raise ValueError('rank/visit shape')
        if (rank != 4) != (axis == 'rank') or (visits != 2) != (axis == 'depth'):
            raise ValueError('single axis')
        self.axis, self.rank, self.visits = axis, rank, visits
        self.adapter = adapter_factory(width=state['A'].shape[1], rank=rank)
        self.adapter.load_state_dict(lift_adapter_state(state,rank,seed=seed),strict=True)
        self.extension = DepthExtension(visits) if axis == 'depth' else StateGateExtension('state') if axis == 'state' else None

    def forward(self, model, embedding, window, *, grad=False, enabled=True, observe=None):
        if tuple(window) not in ((3,3),(15,18)) or len(model.blocks) != 48:
            raise ValueError('window/base layout')
        first,last=window
        calls=[]
        def block(x,l,j):
            calls.append((l,j))
            return checkpoint(model.blocks[l],x,use_reentrant=False) if grad else model.blocks[l](x)
        h=embedding
        for l in range(first): h=block(h,l,0)
        def visit(x,j):
            for l in range(first,last+1): x=block(x,l,j)
            return x
        u=visit(h,0)
        if not enabled: h=u
        elif self.extension is not None: h,_=self.extension(self.adapter,h,u,visit)
        else: h,_=self.adapter.branch(h,u,visit,'sequential_shared_block',True)
        for l in range(last+1,48): h=block(h,l,0)
        if observe is not None:
            observe['block_calls']=tuple(calls)
            observe['routed_expert_calls_per_token']=8*sum(l!=0 for l,_ in calls)
        return model.norm(h)
