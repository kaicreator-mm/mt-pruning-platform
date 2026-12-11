"""Full-prefix nonrecurrent control for EL03 CPU preactivation only."""
from matched_loop import WindowAdapter


class _ParallelBridge:
    def __init__(self, bridge):
        if type(bridge) is not WindowAdapter or bridge.training or any(p.requires_grad for p in bridge.parameters()):
            raise ValueError('exact frozen bridge required')
        self._bridge = bridge

    def branch(self, h, u, visit, mode, enabled=True):
        if mode != 'sequential_shared_block' or enabled is not True:
            raise ValueError('fixed two-visit full-prefix control required')
        return self._bridge.branch(h, u, visit, 'parallel_nonrecurrent_branch', True)


def parallel_control(window, model, x, bridge, *, specialize=True, observe=None):
    """Reuse the same window and sidecars, altering only second-branch input.

    Same physical visit and parameter counts, not proven identical FLOPs or
    wall time. No cached execution: the proxy is deliberately not a module.
    Caller must freeze the experimental policy and exact identities separately.
    """
    if type(specialize) is not bool:
        raise ValueError('fixed specialization flag required')
    return window(model, x, repeat=True, specialize=specialize,
                  observe=observe, bridge=_ParallelBridge(bridge))
