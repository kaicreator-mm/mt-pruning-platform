"""Prepared fit-only matched optimizer step; caller owns approved plan and lease."""
import math
import torch


def matched_step(model, adapter, optimizer, rows, loss_fn):
    """One update with sequential per-row backprop and directional diagnostics.

    Each direction has equal row count. The objective is the mean of row losses,
    not a token-weighted mean. No second forward or retained direction graphs.
    The caller must consume a durable attempt before entry and HOLD on failure.
    """
    rows = tuple(rows)
    dirs = ('zh-my', 'my-zh')
    if not rows or any(r.get('role') != 'fit' or r.get('direction') not in dirs for r in rows):
        raise ValueError('fit-only rows')
    if len({r['group'] for r in rows}) != len(rows) or sum(r['direction'] == dirs[0] for r in rows)*2 != len(rows):
        raise ValueError('unique balanced groups required')
    params = tuple(adapter.named_parameters())
    ids = {id(p) for _, p in params}
    opt_params = [p for g in optimizer.param_groups for p in g['params']]
    if not ids or len(opt_params) != len(ids) or {id(p) for p in opt_params} != ids:
        raise ValueError('optimizer scope')
    if any(not p.requires_grad for _,p in params) or any(p.requires_grad or id(p) in ids for p in model.parameters()):
        raise ValueError('base must be frozen')
    frozen = [(t,t._version) for t in (*model.parameters(),*model.buffers())]
    accum = {d:[torch.zeros_like(p,device='cpu',dtype=torch.float64) for _,p in params] for d in dirs}
    losses = []
    optimizer.zero_grad(set_to_none=True)
    for row in rows:
        loss = loss_fn(model,adapter,row)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError('finite scalar loss')
        gs = torch.autograd.grad(loss, [p for _,p in params], allow_unused=False)
        for i,g in enumerate(gs):
            if not torch.isfinite(g).all():
                raise ValueError('nonfinite gradient')
            accum[row['direction']][i].add_(g.detach().to(device='cpu',dtype=torch.float64))
        losses.append(float(loss.detach()))
        del loss, gs
    if any(t._version != version or t.grad is not None for t,version in frozen):
        raise ValueError('frozen base changed')
    a,b = (accum[d] for d in dirs)
    na = math.sqrt(sum(float(x.square().sum()) for x in a)); nb = math.sqrt(sum(float(y.square().sum()) for y in b))
    dot = sum(float((x*y).sum()) for x,y in zip(a,b))
    for (_,p),x,y in zip(params,a,b):
        p.grad = ((x+y)/len(rows)).to(device=p.device,dtype=p.dtype)
    norm = torch.nn.utils.clip_grad_norm_([p for _,p in params],1.,error_if_nonfinite=True)
    optimizer.step()
    if any(not torch.isfinite(p).all() for _,p in params) or any(t._version != version or t.grad is not None for t,version in frozen):
        raise ValueError('post-step invalid; HOLD consumed attempt')
    return {'groups':len(rows),'mean_loss':sum(losses)/len(rows),'preclip_grad_norm':float(norm),'direction_mean_grad_norms':{dirs[0]:na/(len(rows)/2),dirs[1]:nb/(len(rows)/2)},'direction_cosine':dot/(na*nb) if na and nb else None,'status':'ONE_UPDATE_COMPLETED'}
