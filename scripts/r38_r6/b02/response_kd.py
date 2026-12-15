"""Chunked response-only output distillation for R38-R6 B02. Inputs are supplied by a
qualified caller; no data loading or model admission happens here.

At every response position the student's log-softmax (at a temperature) is scored against
the teacher's distribution restricted to its top-k tokens and renormalized over them:

    L = T^2 * mean_over_positions( -sum_k p_k * log softmax(z / T)[id_k] )

With a temperature of 1 and a one-hot teacher this is the response cross-entropy of
response_ce.py, token for token.
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def response_kd(hidden, ids, start, teacher_ids, teacher_probs, logits_fn, *,
                temperature=1.0, chunk=8, training=False):
    if (hidden.ndim != 3 or hidden.shape[0] != 1 or ids.ndim != 1 or hidden.shape[1] != ids.numel()
            or hidden.shape[1] - start < 1):
        raise ValueError('sequence geometry')
    if type(start) is not int or not 1 <= start < ids.numel() or type(chunk) is not int or not 1 <= chunk <= 32:
        raise ValueError('response span or chunk')
    length = ids.numel() - start
    if (teacher_ids.ndim != 2 or teacher_ids.shape[0] != length or teacher_ids.shape[1] < 1
            or teacher_probs.shape != teacher_ids.shape):
        raise ValueError('teacher geometry')
    if (ids.dtype != torch.long or teacher_ids.dtype != torch.long or teacher_probs.dtype != torch.float32
            or teacher_ids.device != hidden.device or teacher_probs.device != hidden.device
            or not bool(torch.isfinite(teacher_probs).all()) or bool((teacher_probs < 0).any())):
        raise ValueError('teacher dtype/device or values')
    sums = teacher_probs.sum(dim=1)
    if bool(((sums - 1.0).abs() > 1e-3).any()):
        raise ValueError('the teacher distribution of a position is not renormalized over its top-k')
    if type(temperature) not in (int, float) or not 0.0 < temperature <= 10.0 or type(training) is not bool:
        raise ValueError('temperature or mode')
    temperature = float(temperature)
    h, teacher_ids, teacher_probs = hidden[:, start - 1:-1], teacher_ids.to(hidden.device), teacher_probs.to(hidden.device)

    def loss_fn(v, target_ids, target_probs):
        logits = logits_fn(v)
        if logits.ndim != 3 or logits.shape[:2] != v.shape[:2]:
            raise ValueError('logits geometry')
        logp = F.log_softmax(logits.float() / temperature, dim=-1).gather(-1, target_ids.unsqueeze(0))
        return -(target_probs * logp).sum() * temperature * temperature

    terms = []
    for i in range(0, length, chunk):
        v, target_ids, target_probs = h[:, i:i + chunk], teacher_ids[i:i + chunk], teacher_probs[i:i + chunk]
        terms.append(checkpoint(loss_fn, v, target_ids, target_probs, use_reentrant=False) if training
                     else loss_fn(v, target_ids, target_probs))
    loss = torch.stack(terms).sum() / length
    if not bool(torch.isfinite(loss)):
        raise ValueError('nonfinite distillation loss')
    return loss
