"""Bounded read-only resource admission; final shared lease remains mandatory."""
import subprocess,re,time
from recovery_policy import TransientReadError,resource_blockers,wait_for_resources

def snapshot(l):
    try:
        s=l.legacy_lease_json(subprocess.check_output([str(l.LEASE),'status'],text=True,timeout=20))
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,memory.total','--format=csv,noheader,nounits'],text=True,timeout=10)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=10)
    except subprocess.TimeoutExpired as exc:
        raise TransientReadError('resource read timeout') from exc
    rows=raw.strip().splitlines()
    if len(rows)!=1:raise ValueError('single GPU required')
    fields=[x.strip() for x in rows[0].split(',')]
    if len(fields)!=3 or not all(re.fullmatch(r'[0-9]+',x) for x in fields):
        raise ValueError('unknown GPU capacity')
    used,free,total=map(int,fields)
    if total<15000 or used+free>total:raise ValueError('invalid GPU capacity')
    pids=[x.strip() for x in apps.splitlines() if x.strip()]
    if not all(re.fullmatch(r'[0-9]+',x) for x in pids):raise ValueError('unknown compute PID')
    s['gpu_free_mib']=free
    resource_blockers(s)
    s['gpu_capacity']=dict(used_mib=used,free_mib=free,total_mib=total)
    s['gpu_used_mib']=max(s['gpu_used_mib'],used)
    s['gpu_compute_apps']=max(s['gpu_compute_apps'],len(pids))
    return s

def wait_gate(l,deadline,record,*,clock=time.monotonic,sleep=time.sleep,probe=None):
    latest=[]
    def read():
        try:
            s=(probe or (lambda:snapshot(l)))()
        except (ValueError,KeyError,TypeError,subprocess.SubprocessError,OSError) as exc:
            record(dict(event='RESOURCE_SNAPSHOT_UNAVAILABLE',error_type=type(exc).__name__,reason=str(exc)))
            raise
        latest[:]=[s]
        return s
    if clock()>=deadline:raise TimeoutError('resource wait deadline')
    result=wait_for_resources(read,record,seconds=max(0,min(900,deadline-clock())),interval=10,clock=clock,sleep=sleep)
    if result!='READY_FOR_GUARD' or clock()>=deadline:
        raise TimeoutError('resource deferred, no model attempt')
    return latest[0]

def quick_blockers(l,deadline,record,*,clock=time.monotonic,probe=None):
    # Single non-waiting admission probe with the same fail-closed posture:
    # transient or malformed reads raise (the bounded gate owns read retries).
    if clock()>=deadline:raise TimeoutError('resource wait deadline')
    s=(probe or (lambda:snapshot(l)))()
    blockers=resource_blockers(s)
    record(dict(event='RESOURCE_SNAPSHOT',blockers=blockers,snapshot=s))
    if clock()>=deadline:raise TimeoutError('resource wait deadline after quick probe')
    return blockers

def settle(deadline,record,*,reauth,gate,quick,clock=time.monotonic):
    """P1-01: no side effect may run on authority observed before a resource wait.

    gate() is the bounded resource wait. After EVERY return from it, reauth()
    re-verifies exact authority, ledger and uniqueness while the resources are
    still free, and quick() then runs one non-waiting admission probe. If the
    resources were re-occupied during the authority reads, the SAME original
    deadline governs a return to gate(); an expired deadline fails closed
    before any dispatch. No lock or GPU is held while waiting, the deadline is
    never recomputed, and nothing here POSTs, retries or replays a write.
    Returns (reauth_result, last ready snapshot).
    """
    while True:
        if clock()>=deadline:raise TimeoutError('resource wait deadline')
        s=gate()
        if clock()>=deadline:raise TimeoutError('resource wait deadline after gate')
        fresh=reauth()
        if clock()>=deadline:raise TimeoutError('resource wait deadline after authority')
        blockers=quick()
        if clock()>=deadline:raise TimeoutError('resource wait deadline after quick probe')
        if not blockers:return fresh,s
        record(dict(event='ADMISSION_REOCCUPIED',blockers=blockers,reason='resource re-occupied after post-wait authority refresh; bounded rewait within original deadline'))
