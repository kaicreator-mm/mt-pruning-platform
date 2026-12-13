"""Chunked response-only CE for L02. Inputs supplied by qualified caller.
No data loading or model admission is performed here.
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def response_ce(hidden, ids, start, logits_fn, *, chunk=8, training=False):
    if hidden.ndim != 3 or hidden.shape[0] != 1 or ids.ndim != 1 or hidden.shape[1] != ids.numel():
        raise ValueError('sequence geometry')
    if type(start) is not int or not 1 <= start < ids.numel() or type(chunk) is not int or not 1 <= chunk <= 32:
        raise ValueError('response span or chunk')
    if ids.dtype != torch.long or ids.device != hidden.device or type(training) is not bool:
        raise ValueError('target dtype/device or mode')
    h = hidden[:, start-1:-1]
    y = ids[start:]
    def loss_fn(v, target):
        logits = logits_fn(v)
        if logits.ndim != 3 or logits.shape[:2] != v.shape[:2]:
            raise ValueError('logits geometry')
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target, reduction='sum')
    terms=[]
    for i in range(0, y.numel(), chunk):
        v, target = h[:, i:i+chunk], y[i:i+chunk]
        terms.append(checkpoint(loss_fn, v, target, use_reentrant=False) if training else loss_fn(v, target))
    loss=torch.stack(terms).sum()/y.numel()
    if not bool(torch.isfinite(loss)):
        raise ValueError('nonfinite response loss')
    return loss
