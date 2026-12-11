"""Proposed L3 router-only four-arm zero-update technical witness.
No CLI, model loader, authority or GPU admission. Caller must independently
admit exact data, seed, tolerance, bridge, model, source and resource scope.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from matched_loop import WindowAdapter,window_forward
from loop_window import LoopWindow
from cached_window import CachedWindow
from el03_zero_update import zero_update_witness,compare,storage,need
from arm_meter import ArmMeter

ARMS=('SINGLE','SHARED','PAR_ROUTER','LOOP_ROUTER')

class ParallelWitnessBridge(nn.Module):
    """Expose the exact frozen original bridge for cache identity binding.
    Change only second branch input; off still follows original off path.
    """
    def __init__(self,bridge):
        super().__init__()
        need(type(bridge) is WindowAdapter and not bridge.training and all(not p.requires_grad for p in bridge.parameters()),'frozen bridge')
        self.original=bridge
        self.eval()
    def branch(self,h,u,visit,mode,enabled=True):
        need(mode=='sequential_shared_block' and type(enabled) is bool,'parallel policy')
        return self.original.branch(h,u,visit,'parallel_nonrecurrent_branch',enabled)

@torch.no_grad()
def control_witness(model,window,bridge,x,t,baseline_hidden,*,repeat,atol,rtol,check_resource,meter):
    check_resource()
    need(not list(window.parameters()),'inactive control has no trainable sidecar')
    ref=(meter.call('reference',window_forward,model,x,bridge,dict(window=(3,3),mode='sequential_shared_block'))
         if repeat else meter.call('reference',baseline_hidden,t.reshape(1,-1)))
    candidate=meter.call("window",window,model,x,bridge=bridge,repeat=repeat,specialize=False)
    parity=compare(ref,candidate,atol,rtol)
    full=meter.call("logits",model.logits,candidate[:,-1:])
    cache=CachedWindow(window,model,bridge,full_model=True,repeat=repeat,specialize=False,max_tokens=len(t))
    cut=len(t)-1
    meter.call("cache_append",cache.append,x[:,:cut])
    inc=meter.call("cache_append",cache.append,x[:,cut:],logits_vocab=int(model.emb.shape[0]))
    cache_error=compare(full,inc,atol,rtol)
    need(torch.equal(full.argmax(-1),inc.argmax(-1)),'control cache argmax')
    need(set(cache.kv)==set(window.schedule(repeat)),'control logical slots')
    slots=len(cache.kv)
    meter.call("rewind",cache.rewind,cut)
    rewind=compare(inc,meter.call("cache_append",cache.append,x[:,cut:],logits_vocab=int(model.emb.shape[0])),atol,rtol)
    meter.call("reset",cache.reset)
    need(cache.position==0 and not cache.kv,'control cache reset')
    ce=F.cross_entropy(meter.call("logits",model.logits,candidate[:,-2:-1]).reshape(1,-1),t[-1:])
    need(bool(torch.isfinite(ce)),'control CE')
    check_resource()
    return dict(baseline_max_abs=parity,cache_max_abs=cache_error,rewind_max_abs=rewind,
        logical_slots=slots,loss=float(ce),gradient_status='NO_ACTIVE_PARAMETERS_EXPECTED',
        gradient_norms={},active_parameters=0,optimizer_updates=0,free_generation_requests=0)

def four_arm_witness(model,bridge,decode,ids,start,*,seed,atol,rtol,check_resource,baseline_hidden,arm_event=None):
    need(type(seed) is int and 0<=seed<2**31,'pinned seed')
    need(callable(baseline_hidden) and callable(check_resource),'mandatory reference/resource callbacks')
    vocab=int(model.emb.shape[0])
    need(type(ids) is list and 2<=len(ids)<=2048 and all(type(i) is int and 0<=i<vocab for i in ids),'fit IDs')
    need(type(start) is int and 1<=start<len(ids),'response boundary')
    need(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in (atol,rtol)),'tolerance')
    need(type(bridge) is WindowAdapter and not bridge.training and all(not p.requires_grad and p.grad is None for m in (model,bridge) for p in m.parameters()),'frozen model/bridge')
    before=(storage(model),storage(bridge))
    device=model.emb.device
    check_resource()
    t=torch.tensor(ids,device=device,dtype=torch.long)
    with torch.no_grad():x=decode(model.emb[t].contiguous(),model.emb_kind).reshape(1,len(ids),2048)
    rows={}
    # Separate objects, same seed/initial weights; no trained state transferred.
    for arm in ARMS:
        if arm_event is not None:arm_event(arm,"attempt",None)
        meter=ArmMeter(arm,check_resource)
        if arm in ('SINGLE','SHARED'):
            w=LoopWindow((3,3),'control').to(device)
            got=control_witness(model,w,bridge,x,t,baseline_hidden,repeat=arm=='SHARED',atol=atol,rtol=rtol,check_resource=check_resource,meter=meter)
            got['routed_assignments_per_token']=376 if arm=='SINGLE' else 384
            got['added_router_macs_per_token']=0
        else:
            w=LoopWindow((3,3),'router',rank=4,seed=seed).to(device)
            p=w.adapters['3'].router
            need(p.A.numel()+p.B.numel()==8448 and bool(torch.count_nonzero(p.B)==0) and bool(torch.count_nonzero(p.A)>0),'zero-effective rank4 init')
            # Compare exact initial state by byte digest, not retained GPU copy.
            import hashlib
            digest=hashlib.sha256()
            for n,z in sorted(w.state_dict().items()):
                digest.update(n.encode());digest.update(z.detach().cpu().contiguous().numpy().tobytes())
            init=digest.hexdigest()
            if arm=='LOOP_ROUTER':need(init==rows['PAR_ROUTER']['initial_sidecar_sha256'],'matched initialization')
            chosen=ParallelWitnessBridge(bridge) if arm=='PAR_ROUTER' else bridge
            with torch.no_grad():
                orig=meter.call("reference",window_forward,model,x,bridge,dict(window=(3,3),mode='parallel_nonrecurrent_branch' if arm=='PAR_ROUTER' else 'sequential_shared_block'))
                observed=meter.call("window",w,model,x,bridge=chosen,specialize=False)
                reference_error=compare(orig,observed,atol,rtol)
                del orig,observed
            got=zero_update_witness(model,w,chosen,decode,ids,start,atol=atol,rtol=rtol,check_resource=check_resource,baseline_hidden=baseline_hidden,meter=meter)
            need(got['gradient_norms'].get('adapters.3.router.B',0)>0,'independent effective gradient')
            got.update(gradient_status='FINITE_EFFECTIVE_B',active_parameters=8448,routed_assignments_per_token=384,
                       added_router_macs_per_token=8448,initial_sidecar_sha256=init,original_bridge_max_abs=reference_error)
            del chosen
        rows[arm]=got
        del w
        need(before==(storage(model),storage(bridge)),'immutable base/bridge')
        got["measurement"]=meter.finish()
        if arm_event is not None:arm_event(arm,"result",got)
    need(tuple(rows)==ARMS,'four-arm exact coverage')
    return dict(status='TECHNICAL_WITNESS_ONLY_NOT_ACCEPTANCE',arms=rows,fit_tokens=len(ids),response_start=start,
                target_policy='LAST_ADMITTED_RESPONSE_TOKEN_ONLY',optimizer_updates=0,free_generation_requests=0)
