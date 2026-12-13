"""Explicit attention output boundary for an L02 full-prefix fixture."""
from dataclasses import dataclass

@dataclass(frozen=True)
class VisitPolicy:
    layer: int
    visit: int
    def __post_init__(self):
        if type(self.layer) is not int or not 0 <= self.layer < 48:
            raise ValueError('invalid layer')
        if type(self.visit) is not int or self.visit not in (0, 1):
            raise ValueError('invalid visit')

class OutputBoundary:
    def __init__(self, adapter, policy):
        self.adapter = adapter
        self.policy = policy
        self.calls = []
    def begin(self):
        self.calls.clear()
    def residual(self, hidden, projected, *, layer, visit, enabled=True):
        if hidden.shape != projected.shape or hidden.dtype != projected.dtype or hidden.device != projected.device:
            raise ValueError('attention residual geometry')
        active = enabled and (layer, visit) == (self.policy.layer, self.policy.visit)
        if active:
            self.calls.append((layer, visit))
            if len(self.calls) != 1:
                raise ValueError('duplicate selected visit')
            projected = self.adapter(projected)
        return hidden + projected
    def finish(self, *, enabled=True):
        if len(self.calls) != int(enabled):
            raise ValueError('selected visit count mismatch')
