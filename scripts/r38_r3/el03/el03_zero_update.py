"""EL03 CPU-prepared zero-update witness core; no authority or executable entry.
Caller must authenticate R00/Claim/data/lease and exact model/bridge identities.
Never generate tokens, instantiate an optimizer, or publish qualification here.
"""
import math
import torch
from torch.nn import functional as F
from cached_window import CachedWindow
from route_storage_witness import witness_router_window

def need(ok,reason):
    if not ok: raise ValueError(reason)

def storage(m):
    return tuple((n,id(t),t.data_ptr(),t._version) for n,t in
                 list(m.named_parameters())+list(m.named_buffers()))

def compare(a,b,atol,rtol):
    need(a.shape==b.shape and bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()),'finite shape')
    need(bool(torch.allclose(a,b,atol=atol,rtol=rtol)),'numerical parity')
    return float((a.float()-b.float()).abs().max())

def zero_update_witness(model,window,bridge,decode,ids,start,*,atol,rtol,check_resource,baseline_hidden=None,meter=None):
    """One externally admitted fit row; returns diagnostics, not acceptance.
    Tolerances and row identity must be fixed in actual reviewed JIT.
    """
    call=meter.call if meter is not None else lambda name,fn,*args,**kw:fn(*args,**kw)
    vocab=int(model.emb.shape[0])
    need(type(ids) is list and 2<=len(ids)<=2048 and
         all(type(t) is int and 0<=t<vocab for t in ids),'fit token IDs')
    need(type(start) is int and 1<=start<len(ids),'response boundary')
    need(all(type(t) in (int,float) and math.isfinite(t) and t>=0 for t in (atol,rtol)),'pinned tolerances')
    need(all(not p.requires_grad and p.grad is None for m in (model,bridge) for p in m.parameters()),'frozen model/bridge')
    params=dict(window.named_parameters())
    need(params and all(p.requires_grad and p.grad is None for p in params.values()),'clean candidate gradient state')
    before=[storage(m) for m in (model,bridge,window)]
    # Embedding and target are fixed input IDs, never model-generated text.
    check_resource()
    t=torch.tensor(ids,device=model.emb.device,dtype=torch.long)
    with torch.no_grad():
        x=decode(model.emb[t].contiguous(),model.emb_kind).reshape(1,len(ids),2048)
        events=[]
        def observe(l,j,k,*payload):
            need(all(bool(torch.isfinite(z).all()) for z in payload if isinstance(z,torch.Tensor)),'finite observation')
            events.append((l,j,k))
        baseline_error=None
        if baseline_hidden is not None:
            base=call("reference",baseline_hidden,t.reshape(1,-1))
            off=call("window",window,model,x,bridge=bridge,repeat=False,specialize=False)
            baseline_error=compare(base,off,atol,rtol)
            compare(call("logits",model.logits,base[:,-1:]),call("logits",model.logits,off[:,-1:]),atol,rtol)
            del base,off
        ref=call("window",window,model,x,bridge=bridge,repeat=True,specialize=False)
        observed=call("window",window,model,x,bridge=bridge,repeat=True,specialize=False,observe=observe)
        observer_error=compare(ref,observed,atol,rtol)
        expected={(l,j,k) for l in range(window.window[0],window.window[1]+1) for j in (0,1) for k in ('kv','route')}
        need(len(events)==len(expected) and set(events)==expected,'logical observer coverage')
        route_storage=None; full_kv=None
        if all(a.axis=='router' for a in window.adapters.values()):
            cand,route_storage,full_kv=call("window",witness_router_window,window,model,x,bridge)
        else:
            cand=call("window",window,model,x,bridge=bridge,repeat=True,specialize=True)
        initial_error=compare(ref,cand,atol,rtol)
        # Full-prefix vs one fixed continuation; no argmax token is fed back.
        full=call("logits",model.logits,cand[:,-1:])
        cache=CachedWindow(window,model,bridge,full_model=True,max_tokens=len(ids))
        cut=len(ids)-1
        call("cache_append",cache.append,x[:,:cut])
        inc=call("cache_append",cache.append,x[:,cut:],logits_vocab=vocab)
        cache_error=compare(full,inc,atol,rtol)
        need(bool(torch.equal(full.argmax(-1),inc.argmax(-1))),'cache argmax')
        need(set(cache.kv)==set(window.schedule(True)) and cache.position==len(ids),'cache slots')
        slots=len(cache.kv)
        slot_errors=None
        if full_kv is not None:
            slot_errors={}
            for key,(k,v) in full_kv.items():
                ck,cv=cache.kv[key]
                slot_errors[f'{key[0]}:{key[1]}']={'k_max_abs':compare(k,ck,atol,rtol),'v_max_abs':compare(v,cv,atol,rtol)}
            del full_kv
        call("rewind",cache.rewind,cut)
        rewound=call("cache_append",cache.append,x[:,cut:],logits_vocab=vocab)
        rewind_error=compare(inc,rewound,atol,rtol)
        call("reset",cache.reset);need(cache.position==0 and not cache.kv,'reset')
        del ref,observed,cand,full,inc,rewound,cache
    check_resource()
    try:
        y=call("window",window,model,x,bridge=bridge,repeat=True,specialize=True,checkpoint_grad=True)
        # Last admitted response token only; bounded gradient witness, not training.
        logits=call("logits",model.logits,y[:,-2:-1]).reshape(1,vocab)
        loss=F.cross_entropy(logits,t[-1:].reshape(1))
        need(bool(torch.isfinite(loss)),'finite CE')
        call("backward",loss.backward)
        grads={n:float(p.grad.float().norm()) for n,p in params.items() if p.grad is not None}
        need(grads and all(math.isfinite(v) for v in grads.values()),'finite gradients')
        for layer,adapter in window.adapters.items():
            for n,p in adapter.named_parameters():
                if n.endswith('.B') or n=='B':
                    key='adapters.'+layer+'.'+n
                    need(grads.get(key,0)>0,'effective B gradient: '+key)
        need(any(v>0 for v in grads.values()),'effective gradient')
        check_resource()
        result=dict(baseline_max_abs=baseline_error,checkpoint_gradient=True,observer_max_abs=observer_error,initial_max_abs=initial_error,cache_max_abs=cache_error,
                    rewind_max_abs=rewind_error,logical_slots=slots,observations=len(events),
                    route_storage=route_storage,window_kv_slot_errors=slot_errors,
                    gradient_norms=grads,loss=float(loss.detach()),fit_tokens=len(ids),
                    optimizer_updates=0,free_generation_requests=0)
    finally:
        for p in params.values():p.grad=None
    need(before==[storage(m) for m in (model,bridge,window)],'state mutation')
    need(all(p.grad is None for m in (model,bridge) for p in m.parameters()),'frozen gradient')
    return result

