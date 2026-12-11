"""One-shot, predeclared fit witness runner; no GPU launcher or release authority."""
import json
import os
import time
from pathlib import Path
from fit_witness_input import bind_rows,valid_digest,need,ARMS

def durable_json(path,value):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,sort_keys=True,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    fd=os.open(Path(path).parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def run_bound_rows(plan,contract,fit,*,expected_plan_sha256,authenticate,
                   check_resource,witness,output):
    """Consume exactly one independently bound plan, never retry partial work.

    Caller owns authenticated inputs and model/lease lifetime. Witness closure
    must invoke the exact four-arm core on the same model and frozen bridge.
    Result metadata is private to the worker and is not a release receipt.
    """
    need(callable(authenticate) and authenticate() is True,'external admission missing')
    need(callable(check_resource) and callable(witness),'required callbacks')
    need(valid_digest(expected_plan_sha256),'expected plan digest')
    ph,rows=bind_rows(plan,contract,fit)
    need(ph==expected_plan_sha256,'reviewed plan digest mismatch')
    check_resource()
    need(authenticate() is True,'admission drift')
    out=Path(output)
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    durable_json(out/'attempt.json',dict(plan_sha256=ph,configurations=ARMS,rows=len(rows),
        optimizer_updates=0,free_generation_requests=0,status='RESERVED_NO_REPLAY'))
    completed=0
    try:
        for index,row in enumerate(rows):
            need(authenticate() is True,'admission drift')
            check_resource()
            pin=dict(index=index,direction=row['direction'],token_record_sha256=row['token_record_sha256'],
                     tokens=len(row['ids']),response_start=row['start'])
            durable_json(out/f'{index:03d}.attempt.json',pin)
            began=time.monotonic()
            r=witness(row['ids'],row['start'],seed=plan['seed'],atol=plan['atol'],rtol=plan['rtol'],check_resource=check_resource)
            need(r['status']=='TECHNICAL_WITNESS_ONLY_NOT_ACCEPTANCE' and list(r['arms'])==ARMS,'witness identity')
            need(r['fit_tokens']==pin['tokens'] and r['response_start']==pin['response_start'],'witness row coverage')
            need(type(r['optimizer_updates']) is int and r['optimizer_updates']==0 and type(r['free_generation_requests']) is int and r['free_generation_requests']==0,'zero-update budget')
            for a in r['arms'].values():
                need(type(a['optimizer_updates']) is int and a['optimizer_updates']==0 and type(a['free_generation_requests']) is int and a['free_generation_requests']==0,'arm zero budget')
            check_resource()
            durable_json(out/f'{index:03d}.result.json',dict(**pin,wall_seconds=time.monotonic()-began,witness=r))
            completed+=1
        need(authenticate() is True,'admission drift after computation')
        check_resource()
        durable_json(out/'terminal.json',dict(status='COMPUTE_COMPLETE_RELEASE_UNVERIFIED',plan_sha256=ph,
            completed_rows=completed,configuration_count=4,optimizer_updates=0,free_generation_requests=0))
    except Exception as e:
        durable_json(out/'terminal.json',dict(status='HOLD_NO_REPLAY',plan_sha256=ph,
            completed_rows=completed,error_type=type(e).__name__,release_verified=False))
        raise
    return completed
