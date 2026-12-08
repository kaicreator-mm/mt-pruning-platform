"""Static tensor/bank precision and exact aligned payload planning."""
import math
def aligned(n,a):
    if n<0 or a<=0 or a&(a-1):raise ValueError("invalid size/alignment")
    return (n+a-1)//a*a
def q8_bytes(shape):
    if len(shape)!=2 or any(not isinstance(x,int) or x<=0 for x in shape) or shape[0]%32:raise ValueError("Q8_0 rows")
    return shape[0]//32*34*shape[1]
def plan(tensors,alignment=32):
    names=set();out=[];before=after=0
    for r in tensors:
        name=r['name'];n=r['bytes']
        if name in names or not isinstance(n,int) or n<=0:raise ValueError("tensor identity")
        names.add(name)
        # Only learned, stored F16 value projection; keep all other tensors
        # including router, Q/K/O, gate, expert banks unchanged.
        selected=name.startswith('blk.') and name.endswith('.attn_v.weight')
        new=n
        if selected:
            if r['type']!=1 or math.prod(r['shape'])*2!=n:raise ValueError("not genuine F16 value projection")
            new=q8_bytes(r['shape'])
        before+=aligned(n,alignment);after+=aligned(new,alignment)
        out.append(dict(name=name,old_type=r['type'],new_type=8 if selected else r['type'],old_bytes=n,new_bytes=new,changed=selected))
    if len(out)!=766 or sum(r['changed'] for r in out)!=48:raise ValueError("exact 48-layer Fusion layout required")
    return dict(tensors=out,aligned_payload_before=before,aligned_payload_after=after,net_aligned_payload_saved=before-after,alignment=alignment)
