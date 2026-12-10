"""Per-segment durable execution evidence, separate from private token registry.
Worker receipt is provisional; controller seal requires actual release.
No CLI, live authority issuance, or new model dispatch.
"""
import math,time
from segments import require,write,read,sha,sync
from receipt_binding import file_hash
from request_registry import release_ok

def memory_ok(m):
    require(set(m)=={'peak_allocated_mib','peak_reserved_mib'},'memory receipt shape')
    a,r=m['peak_allocated_mib'],m['peak_reserved_mib']
    require(all(type(v) in (int,float) and math.isfinite(v) for v in (a,r)) and 0<=a<=r<=15000,'observed memory gate')

def execute(root,identity,lease,batch,prior_pin,work,*,clock=time.monotonic):
    """Only called within independently admitted, exclusive lease dispatch.
    Reserve before model load; failure leaves a consumed attempt, no replay.
    Work must return private registry's metadata-only manifest and memory.
    """
    require(len(prior_pin)==64 and lease and batch,'receipt identity')
    root.mkdir(mode=0o700,exist_ok=False);sync(root.parent)
    att=dict(identity=identity,lease=lease,batch=batch,prior_registry_sha256=prior_pin)
    write(root/'attempt.json',att)
    t=clock()
    try:
        result=work()
        require(result['lease']==lease and result['batch']==batch,'worker lease drift')
        require(result['provisional_registry']['requests'][-1]['identity_sha256']==sha(identity),'worker request identity drift')
        memory_ok(result['memory'])
        elapsed=clock()-t
        require(math.isfinite(elapsed) and elapsed>=0,'worker time')
        write(root/'worker.json',dict(attempt_sha256=file_hash(root/'attempt.json'),
          lease=lease,batch=batch,registry_sha256=sha(result['provisional_registry']),
          memory=result['memory'],load_inclusive_wall_seconds=elapsed,
          status='PENDING_ACTUAL_RELEASE_AND_CONTROLLER_SEAL'))
        return result
    except BaseException as exc:
        write(root/'failure.json',dict(attempt_sha256=file_hash(root/'attempt.json'),
          error_type=type(exc).__name__,status='HOLD_NO_REPLAY'))
        raise

def seal(root,registry_snapshot,releases):
    """Controller invokes only on actual readback with actual release history.
    Returned metadata pin must be retained outside mutable worker state.
    """
    require({p.name for p in root.iterdir()}=={'attempt.json','worker.json'},'incomplete or unexpected execution receipt')
    att=read(root/'attempt.json');w=read(root/'worker.json')
    require(w['attempt_sha256']==file_hash(root/'attempt.json'),'attempt byte drift')
    require(w['lease']==att['lease'] and w['batch']==att['batch'],'lease drift')
    require(w['status']=='PENDING_ACTUAL_RELEASE_AND_CONTROLLER_SEAL','worker status')
    memory_ok(w['memory'])
    require(math.isfinite(w['load_inclusive_wall_seconds']) and w['load_inclusive_wall_seconds']>=0,'worker time')
    require(w['registry_sha256']==sha(registry_snapshot),'registry drift')
    require(registry_snapshot['requests'][-1]['identity_sha256']==sha(att['identity']),'sealed request identity drift')
    require(release_ok(w,releases),'actual successful release required')
    r=next(x for x in releases if x.get('unit')==w['lease'] and x.get('event')=='release')
    return dict(status='SEGMENT_RELEASE_VERIFIED',identity_sha256=sha(att['identity']),
        prior_registry_sha256=att['prior_registry_sha256'],registry_sha256=w['registry_sha256'],
        attempt_sha256=file_hash(root/'attempt.json'),worker_sha256=file_hash(root/'worker.json'),
        release_sha256=sha(r),lease=w['lease'],batch=w['batch'],memory=w['memory'],
        load_inclusive_wall_seconds=w['load_inclusive_wall_seconds'])
