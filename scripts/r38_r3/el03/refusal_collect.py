"""Caller-only, read-only preworker refusal evidence. No lease mutation."""
import base64
import hashlib
import json
import os
import subprocess
from pathlib import Path
from refusal import classify, parse, unique

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def history_snapshot(path):
    p=Path(path)
    require(p.is_file() and not p.is_symlink(), 'history regular file')
    with p.open('rb') as f:
        before=os.fstat(f.fileno())
        data=f.read()
        after=os.fstat(f.fileno())
    identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
    require(identity(before)==identity(after)==identity(p.stat()) and len(data)==after.st_size, 'history unstable')
    require(not data or data.endswith(b'\n'), 'partial history record')
    return (after.st_dev,after.st_ino),data

def no_unit_or_worker(t,worker):
    require(not os.path.lexists(worker), 'worker path exists')
    p=subprocess.run(['systemctl','--user','show','--no-pager','--property=LoadState,ActiveState,SubState,MainPID,ControlPID,ExecMainStartTimestampMonotonic,ExecMainExitTimestampMonotonic,InvocationID',t['unit']+'.service'],
                     capture_output=True,text=True,timeout=20)
    fields={}
    for line in p.stdout.splitlines():
        key,sep,value=line.partition('=')
        require(bool(sep) and key not in fields,'ambiguous unit property')
        fields[key]=value
    require(p.returncode in (0,1) and fields.get('LoadState')=='not-found'
            and fields.get('ActiveState')=='inactive' and fields.get('SubState')=='dead'
            and fields.get('MainPID')=='0' and fields.get('ControlPID')=='0','unit absence not established')
    require(all(fields.get(k,'0')=='0' for k in ('ExecMainStartTimestampMonotonic','ExecMainExitTimestampMonotonic'))
            and fields.get('InvocationID','') in ('','00000000000000000000000000000000'), 'unit execution evidence')
    return dict(returncode=p.returncode,properties=fields)

def collect(t,worker,history,state,before,unit_before,rc):
    """Authenticate append-only history by prefix and inode. Unknown records fail closed."""
    ident,old=before
    ident_after,new=history_snapshot(history)
    require(ident==ident_after and new.startswith(old),'history replaced or truncated')
    # A pinned wrapper emits plain batch strings. Also reject any prior literal batch
    # anywhere, not only the exact compact JSON field spelling.
    require(t['batch'].encode() not in old,'batch already in history')
    appended=new[len(old):]
    require(bool(appended),'no appended evidence')
    exact=[]
    for raw in appended.splitlines(keepends=True):
        # The wrapper can emit the known legacy refusal serializer. All other
        # records must be strict JSON; ambiguity anywhere in the suffix is HOLD.
        row=parse(raw.decode('utf-8').rstrip('\n'))
        require(type(row) is dict and type(row.get('batch')) is str and type(row.get('event')) is str,'untyped history event')
        if row['batch']==t['batch']:
            exact.append(raw)
    after=no_unit_or_worker(t,worker)
    if os.path.lexists(state):
        s=Path(state)
        require(s.is_file() and not s.is_symlink(),'ambiguous lease state')
        current=json.loads(s.read_text(),object_pairs_hook=unique)
        require(type(current) is dict and type(current.get('batch')) is str and current['batch']!=t['batch'],'own or ambiguous lease state')
    proof=dict(worker_dir_absent=True,unit_inactive=True,main_pid=0,control_pid=0,history_complete=True)
    status=classify(rc=rc,batch=t['batch'],holder=t['holder'],exact_batch_lines=[r.decode('utf-8').rstrip('\n') for r in exact],source_proof=proof)
    require(status=='PREWORKER_RESOURCE_REFUSED_NO_REPLAY','not a proven preworker refusal')
    # Verify history did not drift during service/state observation.
    require(history_snapshot(history)==(ident_after,new),'history changed during proof')
    return dict(status=status,return_code=rc,release_verified=False,
                batch=t['batch'],holder=t['holder'],unit=t['unit'],history_prefix_sha256=hashlib.sha256(old).hexdigest(),
                history_suffix_sha256=hashlib.sha256(appended).hexdigest(),history_inode=list(ident),
                exact_raw_b64=base64.b64encode(exact[0]).decode('ascii'),
                exact_raw_sha256=hashlib.sha256(exact[0]).hexdigest(),unit_before=unit_before,unit_after=after,
                source_proof=proof,scientific_result='NOT_RUN',lease_acquired=False,worker_started=False)
