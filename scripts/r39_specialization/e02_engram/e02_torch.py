"""E02: the memory and the base that carries it, in torch. Imported only where torch is.

The memory writes one vector at every hit into the residual stream at the input of the first layer:
the vector of the key through the output projection, scaled by a gate read from the hidden state at
the hit (the context). The output projection starts at zero, so nothing is written before training.
"""
import torch
from torch import nn


class Memory(nn.Module):
    """One trainable vector a key, a context gate and a zero output projection."""

    def __init__(self, count, hidden=2048, dim=2048, vectors=None):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(count, dim) if vectors is None else vectors.detach().clone().float())
        self.gate = nn.Linear(hidden, 1)
        self.out = nn.Linear(dim, hidden, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, hidden, hits):
        """What the memory adds to the hidden states [batch, positions, hidden] for the hits of the batch:
        a list, a row a request, of (position, number of the key). None when there is no hit."""
        flat = [(b, p, k) for b, row in enumerate(hits) for p, k in row]
        if not flat:
            return None
        rows, positions, keys = (torch.tensor(x, device=hidden.device) for x in zip(*flat))
        vectors = self.out(self.table[keys])
        gates = torch.sigmoid(self.gate(hidden[rows, positions].float()))
        delta = torch.zeros_like(hidden)
        delta.index_put_((rows, positions), (gates * vectors).to(hidden.dtype), accumulate=True)
        return delta

    def parameters_of(self):
        return {'table': self.table.numel(), 'gate': self.gate.weight.numel() + self.gate.bias.numel(),
                'out': self.out.weight.numel()}


class Memoried(nn.Module):
    """The base with the memory at its embedding. The hits of a request are handed to its forward and are
    used by that call alone: the next call, or a request without hits, meets the base itself."""

    def __init__(self, base, memory, embedding='model.embed_tokens'):
        super().__init__()
        self.base, self.memory = base, memory.to(base.device)     # the memory lives where the base lives
        self.armed = None
        base.get_submodule(embedding).register_forward_hook(self._write)

    def _write(self, module, args, output):
        hits, self.armed = self.armed, None
        delta = None if hits is None else self.memory(output, hits)
        return None if delta is None else output + delta

    def forward(self, input_ids=None, attention_mask=None, labels=None, hits=None, **kwargs):
        if hits is not None:
            self.armed = hits
        return self.base(input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs)

    def generate(self, *args, hits=None, **kwargs):
        """Generation of the base with the hits of the request written at its prompt: the first call of the
        generation is the prompt, the hits are spent there."""
        self.armed = hits
        return self.base.generate(*args, **kwargs)
