"""Compare depth schedules and logical KV capacity without model or GPU access.

A fixed per-request visit count is assumed. Dynamic per-token depth is not
supported by the current LogicalKV reference: skipping a visit would leave
that logical slot without the earlier prefix. This is accounting, not an
allocator, native runtime or measured latency prediction.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class DepthBudget:
    window_layers: int
    total_visits: int
    context_tokens: int
    batch_size: int
    kv_heads: int
    head_dim: int
    bytes_per_element: int
    total_layers: int = 48
    moe_layers: int = 47
    experts_per_visit: int = 8

    def __post_init__(self):
        values = tuple(vars(self).values())
        if any(type(x) is not int or x < 1 for x in values):
            raise ValueError('positive integer layout')
        if self.total_visits not in (2,3,4) or self.window_layers > self.moe_layers or self.moe_layers > self.total_layers:
            raise ValueError('visit or layer layout')

    def summary(self):
        extra = self.window_layers * (self.total_visits - 1)
        slot_bytes = 2 * self.context_tokens * self.batch_size * self.kv_heads * self.head_dim * self.bytes_per_element
        return {
            'physical_layers': self.total_layers,
            'logical_slots': self.total_layers + extra,
            'extra_slots': extra,
            'routed_expert_visits_per_token': self.experts_per_visit * (self.moe_layers + extra),
            'base_kv_payload_bytes': self.total_layers * slot_bytes,
            'extra_kv_payload_bytes': extra * slot_bytes,
            'total_kv_payload_bytes': (self.total_layers + extra) * slot_bytes,
            'status': 'THEORETICAL_FIXED_DEPTH_PAYLOAD_ONLY'
        }


def require_prefix_complete(schedule, total_visits):
    """Validate a schedule before any cache work; no speculative backfill."""
    if total_visits not in (2,3,4) or not schedule:
        raise ValueError('schedule')
    if any(type(n) is not int or n != total_visits for n in schedule):
        raise ValueError('dynamic depth requires separately qualified prefix policy')
    return True
