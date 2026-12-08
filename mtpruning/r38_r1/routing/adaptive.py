"""Conditional original-ID routing plan. No mask-as-sparse claim.

The calibration receipt is supplied by D02, bound to the exact checkpoint,
layer, visit, direction/context and support stratum. No fitting on evaluation
data or absolute quality claim in this planning module.
"""
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class Calibration:
    checkpoint: str
    layer: int
    visit: int
    stratum: str
    k: int
    error_upper: float
    source_groups: int
    receipt: str
@dataclass(frozen=True)
class Decision:
    ids: tuple
    weights: tuple
    k: int
    reason: str
    visit: int

def select(*, ids, weights, bank_ids, checkpoint, layer, visit, stratum,
           memory_accepted, current_context_supported, calibration=(),
           sparse_supported=False, allowed_error=.05):
    ids=tuple(ids);weights=tuple(weights);bank=tuple(bank_ids)
    if len(ids)!=8 or len(set(ids))!=8 or len(weights)!=8 or len(set(bank))!=len(bank) or not set(ids)<=set(bank):
        raise ValueError("invalid exact original-ID Top8/bank")
    if any(not isinstance(x,int) or x<0 for x in bank) or not all(math.isfinite(w) and w>=0 for w in weights) or sum(weights)<=0:
        raise ValueError("invalid weights/bank")
    if visit not in (0,1) or not 0<=layer<48 or not math.isfinite(allowed_error) or allowed_error<=0:
        raise ValueError("invalid visit/budget")
    def fallback(reason):return Decision(ids,weights,8,reason,visit)
    if not sparse_supported:return fallback("NO_ACTUAL_SPARSE_KERNEL")
    if not current_context_supported or not memory_accepted:return fallback("CONTEXT_OR_MEMORY_UNSUPPORTED")
    for k in (4,6):
        rows=[r for r in calibration if (r.checkpoint,r.layer,r.visit,r.stratum,r.k)==(checkpoint,layer,visit,stratum,k)]
        if len(rows)!=1:continue
        r=rows[0]
        if not r.receipt or r.source_groups<8 or not math.isfinite(r.error_upper) or not 0<=r.error_upper<=allowed_error:continue
        kept=weights[:k];mass=sum(kept)
        if mass<=0:continue
        return Decision(ids[:k],tuple(w*sum(weights)/mass for w in kept),k,"CALIBRATED_SPARSE",visit)
    return fallback("NO_BOUND_CALIBRATION")

def plan_visits(*, loop_requested, sequence_cache_policy_proven, extra_visit_calibrated):
    # A new per-token cache policy is not enabled merely by a routing decision.
    return (0,1) if loop_requested and sequence_cache_policy_proven and extra_visit_calibrated else (0,)

def execute_sparse(decision, expert, x):
    """Reference executor, invokes only listed experts; NOT a native GPU kernel."""
    if decision.k!=len(decision.ids) or decision.k not in (4,6,8) or len(decision.weights)!=decision.k:
        raise ValueError("invalid decision")
    y=None;calls=[]
    for e,w in zip(decision.ids,decision.weights):
        z=expert(e,x)*w
        y=z if y is None else y+z
        calls.append(e)
    return y,dict(routed_calls=len(calls),original_expert_ids=calls,visit=decision.visit)
