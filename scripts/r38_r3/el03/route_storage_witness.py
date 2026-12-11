"""CPU-prepared exact router-only witness; no authority, model load or GPU launch."""
import torch
from torch.nn import functional as F

def need(ok, reason):
    if not ok: raise ValueError(reason)

def bank_identity(bank):
    t=bank.packed
    return (id(bank),id(t),t.untyped_storage().data_ptr(),t._version)

def validate_route(x,moe,adapter,visit,ids,weights):
    v=x.reshape(-1,2048)
    logits=F.linear(v.float(),moe.router)
    if visit==1:
        logits=logits+F.linear(F.linear(v.float(),adapter.A),adapter.B)
    p=logits.sigmoid()
    expected=(p+moe.bias).topk(8,dim=-1,sorted=False).indices
    raw=p.gather(1,expected)
    w=raw/(raw.sum(-1,keepdim=True)+1e-20)*2.826
    need(ids.dtype==torch.long and torch.equal(ids,expected),'route ID mismatch')
    need(weights.dtype==torch.float32 and torch.equal(weights,w),'unbiased weight mismatch')
    need(bool(torch.isfinite(weights).all()),'nonfinite routing')
    return expected.unique().tolist()

@torch.no_grad()
def witness_router_window(window,model,x,bridge):
    """Observe original n2 and actual bank/shared calls without replacing forward.
    Compare only the approved window; return compact metadata plus logical KV.
    """
    need(all(a.axis=='router' for a in window.adapters.values()),'router-only witness')
    lo,hi=window.window
    need(not any(p.requires_grad for p in model.parameters()),'frozen model')
    before={};records={};norm={};calls={};shared={};kv={};handles=[]
    def hook_norm(layer):
        def hook(module,args,out):
            need(layer not in norm,'unconsumed norm')
            norm[layer]=out.detach()
        return hook
    def hook_bank(layer,kind):
        def hook(module,args):
            need(len(args)==2 and type(args[1]) is int,'bank invocation')
            calls[layer][kind].append((args[1],bank_identity(module)))
        return hook
    def hook_shared(layer):
        def hook(module,args):
            shared[layer].append(id(module))
        return hook
    try:
        for l in range(lo,hi+1):
            b=model.blocks[l];m=b.mlp
            before[l]={k:bank_identity(getattr(m,k)) for k in ('gate','up','down')}
            need(len({v[2] for v in before[l].values()})==3,'aliased expert banks')
            calls[l]={k:[] for k in before[l]};shared[l]=[]
            handles.append(b.n2.register_forward_hook(hook_norm(l)))
            for k in before[l]:
                handles.append(getattr(m,k).register_forward_pre_hook(hook_bank(l,k)))
            handles.append(m.shared.register_forward_pre_hook(hook_shared(l)))
        need(len({v[2] for d in before.values() for v in d.values()})==3*(hi-lo+1),'cross-layer bank alias')
        def observe(l,j,kind,*payload):
            key=(l,j)
            if kind=='kv':
                need(key not in kv,'duplicate logical KV')
                k,v=payload
                need(k.shape==v.shape==(x.shape[0],4,x.shape[1],128),'KV geometry')
                need(bool(torch.isfinite(k).all() and torch.isfinite(v).all()),'KV finite')
                kv[key]=(k,v)
            elif kind=='route':
                need(key not in records and l in norm,'route coverage')
                m=model.blocks[l].mlp
                ids,weights=payload
                expected=validate_route(norm.pop(l),m,window.adapters[str(l)].router,j,ids,weights)
                for k,events in calls[l].items():
                    need(events==[(i,before[l][k]) for i in expected],'expert call/storage mismatch')
                    events.clear()
                records[key]=dict(token_positions=ids.shape[0],routed_assignments=ids.numel(),
                    unique_experts=len(expected),weight_sum_max_error=float((weights.sum(-1)-2.826).abs().max()))
            else:raise ValueError('unknown observation')
        out=window(model,x,bridge=bridge,repeat=True,specialize=True,observe=observe)
        expected={(l,j) for l in range(lo,hi+1) for j in (0,1)}
        need(set(records)==set(kv)==expected and not norm,'logical coverage')
        for l in range(lo,hi+1):
            m=model.blocks[l].mlp
            need(shared[l]==[id(m.shared)]*2,'shared FFN invocation/identity')
            need(all(not v for v in calls[l].values()),'unconsumed bank calls')
            need(before[l]=={k:bank_identity(getattr(m,k)) for k in before[l]},'bank mutation')
        return out,dict(visits={f'{l}:{j}':records[l,j] for l,j in sorted(records)},
            unique_physical_banks=3*(hi-lo+1),shared_ffn_calls=2*(hi-lo+1)),kv
    finally:
        for h in reversed(handles):h.remove()
