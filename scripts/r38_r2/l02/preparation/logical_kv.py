"""CPU reference for visit-isolated KV and atomic chunk progression, not native KV."""
import torch

class LogicalKV:
    def __init__(self, layers, visits, max_tokens):
        if not layers or len(set(layers)) != len(layers) or visits not in (2,3,4) or max_tokens < 1:
            raise ValueError('layout')
        self.keys = tuple((l,v) for v in range(visits) for l in layers)
        self.max_tokens = max_tokens
        self.position = 0
        self._cache = {}
        self._pending = None
        self._length = 0

    def begin(self, position, length):
        if self._pending is not None or position != self.position or length < 1 or position+length > self.max_tokens:
            raise ValueError('chunk position or budget')
        self._pending = {}
        self._length = length

    def append(self, key, k, v):
        if self._pending is None or key not in self.keys or key in self._pending:
            raise ValueError('logical slot')
        if k.ndim != 4 or k.shape != v.shape or k.shape[-2] != self._length or k.dtype != v.dtype or k.device != v.device:
            raise ValueError('KV shape or dtype')
        if not torch.isfinite(k).all() or not torch.isfinite(v).all():
            raise ValueError('nonfinite KV')
        old = self._cache.get(key)
        if old is not None:
            if old[0].shape[:-2] != k.shape[:-2] or old[0].shape[-1] != k.shape[-1] or old[0].dtype != k.dtype or old[0].device != k.device:
                raise ValueError('KV layout drift')
            k,v = torch.cat((old[0],k),dim=-2),torch.cat((old[1],v),dim=-2)
        else:
            if self.position: raise ValueError('missing prefix')
            k,v = k.clone(),v.clone()
        self._pending[key] = (k.detach().clone(),v.detach().clone())
        return k,v

    def commit(self):
        if self._pending is None or set(self._pending) != set(self.keys):
            raise ValueError('incomplete logical slots')
        self._cache = self._pending
        self.position += self._length
        self.abort()

    def abort(self):
        self._pending = None
        self._length = 0

    @property
    def payload_bytes(self):
        return sum(t.numel()*t.element_size() for pair in self._cache.values() for t in pair)
