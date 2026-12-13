"""L02 four-arm logical visit schedule. No mutable projection wrappers."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Visit:
    layer:int
    visit:int
    adapted:bool

ARMS=('BASE','BARE_REPEAT','NONREPEAT_ADAPTER','REPEAT_ADAPTER')

def schedule(arm,layer):
    if arm not in ARMS or type(layer) is not int or not 0<=layer<48:
        raise ValueError('arm or layer')
    repeat=arm in ('BARE_REPEAT','REPEAT_ADAPTER')
    out=[]
    for i in range(48):
        out.append(Visit(i,0,i==layer and arm=='NONREPEAT_ADAPTER'))
        if i==layer and repeat:
            out.append(Visit(i,1,arm=='REPEAT_ADAPTER'))
    return tuple(out)

def execute(blocks,x,arm,layer,adapter=None,*,adapted_forward=None,replay=None):
    """Use pristine physical blocks. A replay callback may checkpoint each pure closure."""
    visits=schedule(arm,layer)
    active=arm in ('NONREPEAT_ADAPTER','REPEAT_ADAPTER')
    if len(blocks)!=48 or len({id(b) for b in blocks})!=48:
        raise ValueError('48 distinct physical blocks required')
    if active!=(adapter is not None) or (active and not callable(adapted_forward)):
        raise ValueError('adapter mismatch')
    for block in blocks:
        projection=getattr(block,'o',None)
        if hasattr(projection,'adapter') and hasattr(projection,'projection'):
            raise ValueError('pre-wrapped attention output forbidden')
        if any(p.requires_grad for p in block.parameters()):
            raise ValueError('base must be frozen')
    def closure(block,selected):
        def forward(v):
            return adapted_forward(block,v,adapter) if selected else block(v)
        return forward
    for v in visits:
        fn=closure(blocks[v.layer],v.adapted)
        x=replay(fn,x) if replay is not None else fn(x)
    return x

def run_matched_arm(blocks,x,arm,layer,adapter,rot,*,training=False):
    """Bridge to existing stateless post-o adapter path and PyTorch checkpoint."""
    if type(training) is not bool:raise ValueError('training policy')
    from full_prefix_output import adapted_block
    from torch.utils.checkpoint import checkpoint
    def adapted(b,z,a):return adapted_block(b,z,a,rot)
    def replay(f,z):return checkpoint(f,z,use_reentrant=False)
    return execute(blocks,x,arm,layer,adapter,adapted_forward=adapted,replay=replay if training else None)
