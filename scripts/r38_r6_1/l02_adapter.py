"""R38-R6.1 L02 bounded state-delta adapter and matched direct/recurrent paths.

The direct control corrects h1 with h1-h0 after one window visit. The recurrent arm corrects
h2 with h2-h1 after a second visit of the same two blocks. Both then use the identical frozen
remainder. The output projection starts at zero and every residual element is bounded.
"""
import torch

import kv_generate


class StateDeltaAdapter(torch.nn.Module):
    def __init__(self, hidden_size, rank=4, bound=0.1):
        super().__init__()
        if hidden_size <= 0 or rank <= 0 or bound <= 0:
            raise ValueError('invalid state-delta geometry')
        self.down = torch.nn.Linear(hidden_size, rank, bias=False)
        self.up = torch.nn.Linear(rank, hidden_size, bias=False)
        self.bound = float(bound)
        torch.nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, delta):
        return self.bound * torch.tanh(self.up(self.down(delta.float())).to(delta.dtype))

    @property
    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())


def state_delta_logits(model, ids, adapter, layers, window, decode, *, state_adapter=None,
                       recurrent=False, theta=kv_generate.ROPE_THETA, experts=None, last_only=True,
                       training=False):
    """Full-prefix next-token logits for the matched direct or recurrent state-delta path."""
    packed = model.emb[torch.tensor(ids, device=model.emb.device)].contiguous()
    x = decode(packed, model.emb_kind).reshape(1, len(ids), -1)

    def forward(index, value):
        hook = None if adapter is None or index not in layers else lambda projected: adapter(index, projected)
        return kv_generate.prefill_block(model.blocks[index], value, hook, theta=theta, experts=experts)[0]

    def run(index, value):
        if training:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(forward, index, value, use_reentrant=False)
        return forward(index, value)

    h0 = None
    for index in range(window['end'] + 1):
        if index == window['start']:
            h0 = x
        x = run(index, x)
    h1 = x
    if h0 is None:
        raise ValueError('window start was not visited')
    if recurrent:
        h2 = h1
        for index in range(window['start'], window['end'] + 1):
            h2 = run(index, h2)
        delta, state = h2 - h1, h2
    else:
        delta, state = h1 - h0, h1
    if state_adapter is not None:
        state = state + state_adapter(delta)
    for index in range(window['end'] + 1, len(model.blocks)):
        state = run(index, state)
    output = state[:, -1:] if last_only else state
    return model.logits(model.norm(output))
