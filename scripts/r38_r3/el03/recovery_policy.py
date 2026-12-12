"""Small CPU-only recovery primitives for a future authorized night queue.

This module does not issue claims, run training, acquire locks, or start timers.
Callers must bind the accepted exact execution contract and shared guard.
"""
import time

class TransientReadError(Exception):
    """Explicitly classified transient error from an idempotent read."""

def read_with_retry(read, record, *, delays=(2,5,10), sleep=time.sleep):
    """Retry only caller-classified transport failures on read-only operations."""
    for i in range(len(delays)+1):
        try:
            return read()
        except TransientReadError as exc:
            record(dict(event="READ_TRANSIENT", attempt=i+1, reason=str(exc)))
            if i==len(delays):
                raise
            sleep(delays[i])

def resource_blockers(s):
    """A known busy snapshot is recoverable; malformed snapshots never admit."""
    if type(s) is not dict:
        raise ValueError("resource snapshot type")
    for k in ("gpu_used_mib","gpu_compute_apps","mt_procs","locks_all_free","free_bytes","gpu_free_mib"):
        if type(s.get(k)) is not int or s[k]<0:
            raise ValueError("unknown resource field "+k)
    if type(s.get("load1")) not in (int,float) or not 0<=s["load1"]<float("inf"):
        raise ValueError("unknown CPU load")
    if s["locks_all_free"] not in (0,1) or type(s.get("mt_active_units")) is not str or "lease" not in s:
        raise ValueError("unknown lock/lease/unit state")
    if s["lease"] is not None and type(s["lease"]) is not dict:
        raise ValueError("malformed lease")
    return [k for k,ok in (
        ("gpu_used_mib",s["gpu_used_mib"]==0),
        ("gpu_compute_apps",s["gpu_compute_apps"]==0),
        ("mt_procs",s["mt_procs"]==0),
        ("mt_active_units",s["mt_active_units"]==""),
        ("locks_all_free",s["locks_all_free"]==1),
        ("lease",s["lease"] is None),
        ("load1",s["load1"]<6),
        ("free_bytes",s["free_bytes"]>=12*1024**3),
        ("gpu_free_mib",s["gpu_free_mib"]>=15000)) if not ok]

def wait_for_resources(probe, record, *, seconds=900, interval=10,
                       clock=time.monotonic, sleep=time.sleep):
    """No locks/GPU held here; wait for temporary contention, not for authorization.
    The caller must still recheck exact authority, acquire the shared guard and
    recheck GPU capacity under the lease before model initialization.
    """
    if not 0<=seconds<=900 or not 1<=interval<=60:
        raise ValueError("resource wait limits")
    end=clock()+seconds
    while True:
        try:
            snap=probe()
            blockers=resource_blockers(snap)
            record(dict(event="RESOURCE_SNAPSHOT",blockers=blockers,snapshot=snap))
            if not blockers and clock()<=end:
                return "READY_FOR_GUARD"
        except TransientReadError as exc:
            record(dict(event="RESOURCE_READ_TRANSIENT",reason=str(exc)))
        left=end-clock()
        if left<=0:
            record(dict(event="DEFERRED_RESOURCE",science_spend=0))
            return "DEFERRED_RESOURCE"
        sleep(min(interval,left))

def choose_next(entries, receipts):
    """Return only explicitly ready, authorized, exact and dependency-qualified work.
    A deferred/failed task does not block other unrelated qualified entries.
    Receipt verification remains the caller's responsibility.
    """
    for e in entries:
        if e.get("status")!="READY" or e.get("exact_authority_verified") is not True or not e.get("command"):
            continue
        deps=e.get("dependency_requirements")
        if type(deps) is not dict:
            continue
        if any(not isinstance(allowed,list) or not allowed or receipts.get(dep) not in allowed
               for dep,allowed in deps.items()):
            continue
        return e["task"]
    return None

def failure_action(kind, *, checkpoint_verified=False, resume_authorized=False):
    """No implicit POST replay or model restart. Only known recoverable cases."""
    if kind in ("RESOURCE_BUSY","PREWORKER_RESOURCE_REFUSED"):
        return "DEFER_AND_RECHECK_AUTHORITY"
    if kind=="TRANSIENT_READ":
        return "RETRY_READ_ONLY"
    if kind=="AMBIGUOUS_WRITE":
        return "RECONCILE_EXISTING_RECEIPT_NO_REPOST"
    if kind=="TRAINING_INTERRUPTED" and checkpoint_verified and resume_authorized:
        return "RESUME_AUTHORIZED_CHECKPOINT"
    if kind=="QUALITY_NEGATIVE":
        return "RETAIN_NEGATIVE_SKIP_DEPENDENTS"
    return "HOLD_TASK_CONTINUE_INDEPENDENT_WORK"
