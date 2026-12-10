"""CPU reference: compact GQA with absolute RoPE positions, not native runtime."""
import torch

Q_HEADS, KV_HEADS, HEAD_DIM = 32, 4, 128
ROPE_BASE = 11158840.0


def rope(x, start):
    inv = 1.0 / (ROPE_BASE ** (torch.arange(0, HEAD_DIM, 2, device=x.device, dtype=torch.float32) / HEAD_DIM))
    t = torch.arange(start, start + x.shape[-2], device=x.device, dtype=torch.float32)[:, None] * inv
    emb = torch.cat((t, t), -1)
    a, b = x.chunk(2, -1)
    return x * emb.cos().to(x.dtype) + torch.cat((-b, a), -1) * emb.sin().to(x.dtype)


def compact_attention(q, k, v, position, *, cache=None, key=None):
    """Inputs are already projected and Q/K normalized. Store rotated K once."""
    if type(position) is not int or position < 0 or q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError('layout')
    batch, heads, length, dim = q.shape
    if length < 1 or batch < 1 or heads != Q_HEADS or dim != HEAD_DIM or k.shape != (batch, KV_HEADS, length, HEAD_DIM):
        raise ValueError('GQA geometry')
    if any(t.device.type != 'cpu' or t.dtype != q.dtype or not t.is_floating_point() or not torch.isfinite(t).all() for t in (q,k,v)):
        raise ValueError('CPU finite matching dtype required')
    if (cache is None and (position != 0 or key is not None)) or (cache is not None and (position != cache.position or key is None)):
        raise ValueError('prefix position')
    q, k = rope(q, position), rope(k, position)
    if cache is not None:
        k, v = cache.append(key, k, v)
    if k.shape[-2] != position + length:
        raise ValueError('prefix coverage')
    q = q.reshape(batch, KV_HEADS, Q_HEADS // KV_HEADS, length, HEAD_DIM)
    scores = torch.einsum('bgrtd,bgsd->bgrts', q, k) * HEAD_DIM ** -.5
    mask = torch.arange(k.shape[-2])[None, :] <= torch.arange(position, position+length)[:, None]
    p = scores.masked_fill(~mask, -torch.inf).softmax(-1, dtype=torch.float32).to(q.dtype)
    return torch.einsum('bgrts,bgsd->bgrtd', p, v).reshape(batch,Q_HEADS,length,HEAD_DIM)
