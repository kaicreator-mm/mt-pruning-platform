"""L02 attention-output-only low-rank residual, not an installed model hook."""
import torch
from torch import nn

class OutputAdapter(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        if not 0 < rank <= width:
            raise ValueError('invalid rank')
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, attention_output, *, enabled=True):
        if not enabled:
            return attention_output
        delta = self.up(self.down(attention_output.to(self.down.weight.dtype)))
        return attention_output + delta.to(attention_output.dtype)


def matched_pair(width, rank, seed):
    """Same start and capacity, separate storage for nonloop and loop arms."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nonloop = OutputAdapter(width, rank)
        loop = OutputAdapter(width, rank)
        loop.load_state_dict(nonloop.state_dict())
    return nonloop, loop
