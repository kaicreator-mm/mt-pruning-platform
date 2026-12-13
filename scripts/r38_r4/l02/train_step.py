"""Bounded adapter-only optimizer step; data and model authority stay with caller."""
import math
import torch
from response_ce import response_ce


def step(adapter, optimizer, hidden_fn, logits_fn, ids, start, *, guard, frozen_identity, expected_frozen, chunk=8):
    params=dict(adapter.named_parameters())
    if set(params)!={'down.weight','up.weight'} or not all(p.requires_grad for p in params.values()):
        raise ValueError('standalone adapter required')
    opt_params=[p for group in optimizer.param_groups for p in group['params']]
    if len(opt_params)!=len(params) or {id(p) for p in opt_params}!={id(p) for p in params.values()}:
        raise ValueError('optimizer parameter mismatch')
    def check():
        guard()
        if frozen_identity()!=expected_frozen:
            raise RuntimeError('frozen identity drift')
    check()
    optimizer.zero_grad(set_to_none=True)
    loss=response_ce(hidden_fn(ids),ids,start,logits_fn,chunk=chunk,training=True)
    loss.backward()
    norms={}
    for name,p in params.items():
        if p.grad is None or not bool(torch.isfinite(p.grad).all()):
            raise ValueError('missing or nonfinite adapter gradient')
        norms[name]=float(p.grad.detach().float().norm())
    if not all(math.isfinite(v) for v in norms.values()) or max(norms.values())<=0:
        raise ValueError('ineffective gradient')
    # A zero-initialized up projection legitimately gives a zero down gradient initially.
    check()
    optimizer.step()
    if not all(bool(torch.isfinite(p).all()) for p in params.values()):
        raise RuntimeError('nonfinite adapter after step; stop segment')
    check()
    return {'loss':float(loss.detach()),'gradient_norms':norms,'response_tokens':ids.numel()-start}
