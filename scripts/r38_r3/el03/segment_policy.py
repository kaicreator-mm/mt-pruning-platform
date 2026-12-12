"""Planning/selection only. No launch, no authorization, no claim writes."""

def eligible_segments(segments, verified_receipts):
    # Explicit readiness and exact per-segment authority remain mandatory.
    return [s["id"] for s in segments
            if s.get("status")=="READY"
            and s.get("exact_authority_verified") is True
            and s.get("command")
            and isinstance(s.get("requires"),list)
            and all(r in verified_receipts for r in s["requires"])]

def closure_status(segments, results, task):
    relevant=[s for s in segments if s["task"]==task]
    if not relevant:return "HOLD"
    # Partial or failed required result cannot count as complete positive.
    if any(results.get(s["id"])!="PASS" for s in relevant if s["required_for_task_closure"]):
        return "HOLD"
    # Optional omissions must have an authorized typed disposition, not just a skip.
    if any(results.get(s["id"]) not in ("PASS","AUTHORIZED_NOT_RUN")
           for s in relevant if not s["required_for_task_closure"]):
        return "HOLD"
    return "READY_FOR_INDEPENDENT_RESULT_REVIEW"

def remaining_budget(cap, recorded, proposed):
    keys=("candidate_arms","optimizer_steps_all_arms","new_free_generation_requests")
    for k in keys:
        if any(type(d.get(k)) is not int or d[k]<0 for d in (cap,recorded,proposed)):
            raise ValueError("bad budget "+k)
        if recorded[k]+proposed[k]>cap[k]:
            return False
    return True
