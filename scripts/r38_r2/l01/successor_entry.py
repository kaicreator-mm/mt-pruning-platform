"""Canonical one-successor V4 entry; requires independently accepted exact admission.
No dispatch is authorized by this code or its CPU tests.
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

STAGE=Path.home()/'.cache/mt-pruning/r38-r2-l01-matched-v1'
CODE=STAGE/'reference-grouped-recovery-v4'
V3_CODE=STAGE/'reference-grouped-recovery-v3'
V3_FILES={
  "actual-formal-partial-v1.json": "207eea544dd94ae8cb2c4a0597b86adf40f9d82815f2de49506d651410f22fdf",
  "all-request-feasibility.json": "5b5df2a5bf47f28e44765969698f8b95b41b772819793884098f6fd4b9e9242b",
  "continuation-resource-plan.json": "47cdfb66298cccc9324e8c6f5db1b56c706730da4e9ff4652faf86a3bcaa203c",
  "continuation_resource_plan.py": "3bc5391db4f5b4c6e24e98d87b8a553d4b12b4949f2033f3ecbf970c1c45f163",
  "direct_feasibility.py": "81bb23ae60c45db370b9fc33964ce9abc7974fa9533407da7310b1f62c0d5992",
  "grouped_continuation.py": "1369660b602621ec6b5265073ebfbfbd4b7d23baa5a02fb14fd0590d174f4828",
  "grouped_recovery_v3.py": "151db47328517b4f24d7e278070f872b6eb4dd37860aff1ec261cc560bebcefb",
  "metric-identity.json": "9a4d5f4f76089c097914ac303c812bbea61e877bdd7fc474de920cd94311448b",
  "metric_identity.py": "8e6caa005f32ddfcc7d8e7dbbb260fe0bd9b27563880e760f4e5505810dba9fa",
  "parity_driver_v2.py": "e0aa1adcd807780b6ffd64593d2de3f813a6952c5b851af723e06c97191c6dd8",
  "parity_witness.py": "8506becbaf10f44fcf9c521f2bb80ec56fc36fd13ec9c12e23c58378f24e9d2c",
  "receipt_binding.py": "42b856ac406311755892e767ff3aa203486bc900f5da4634b452b3f004ca4fcd",
  "request_registry.py": "7833fee03c883d315cca0206c801f89f26e1fa779f6f2f2e13d6c75bd9e6afc9",
  "runtime-fingerprint/admission.py": "23c982611cbf59a96ab84b141deae95ff53fcfab0f15929f2eed62b91bd0101e",
  "runtime-fingerprint/runtime_identity.py": "b8e35b9a4bd44f47db83e0635b10303cd6828a399f3921c6370197a142e0e59b",
  "segments.py": "5bfcdfdbb6b8391154610b7c4d13c0e867efca94e3a116e5bc6a69cf769d0eee",
  "training_evidence.py": "619f5b60ceadeae107ead19682268c8e601f954be84ce53e7edc63f48a4fbb5b"
}
FILES={'successor_entry.py','successor_boundary.py','successor_journal.py','successor_loop.py',
       'successor_history.py','successor_worker.py','successor_backend.py'}
BRANCH='research/r38-r3-preactivation'
LABEL='OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_GROUPED_FORMAL_RECOVERY_V4_EXACT_ADMISSION\n'
REVIEW_LABEL='MT_PRUNING_R38_R2_L01_V4_CUMULATIVE_IMPLEMENTATION_INDEPENDENT_ACCEPTANCE'
JIT_LABEL='MT_PRUNING_R38_R2_L01_V4_SOURCE_CURRENTNESS_JIT'
OWNER_ID=7603847416
DESIGN_ID=7603520797
PRIOR_ID=7591505732
PLAN_CANONICAL='c8164ba066011c3cddafdfcb9f333f23140e72a6b1f4d00f77e34fc5d154695b'
EXPECTED=dict(completed=65,reserved_leases=66,reserved_requests=67,segments=270,decisions=3890,
              next_logical=66,next_physical=67,inherited_wall_seconds=30889,
              request_count=192,lease_count=384,max_outer_request_reservations=193,
              segment_cap=7680,decision_cap=640,aggregate_decision_cap=122880,segment_quantum=16,
              wall_seconds=604800,original_deadline_epoch=1797510014.8991466,wait_cap_seconds=1800,
              lease_minutes=180,gpu_mib=15000,unit='mt-pruning-l01-formal-recovery-v4')
PINS=dict(prior_terminal_sha256='20ebc1981a52eeaca4fa5a4049beed5440e05c1a5f56310cde9176055ce715e5',
          prior_closure_sha256='d56e1d4c5817d965ce0fc85ca24df853602a1b507cb574db80346f7b13c8e03f',
          request66_sha256='e358ac9464b2324568214cde53b3d71d21432ad179cefcbfeae55ec18cc26f3f',
          request66_identity_sha256='ec9b6f6ef9c2ab773b1b0a00ce8366e3bb9a75240580a796026a44e6cab61e83',
          canonical_plan_sha256=PLAN_CANONICAL)


def require(ok,msg):
    if not ok: raise ValueError(msg)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def file_hash(p):
    require(p.is_file() and not p.is_symlink(),'code file type')
    return digest(p.read_bytes())


def verify_files(root,expected):
    require(root.is_dir() and not root.is_symlink(),'code root')
    for f,h in expected.items(): require(file_hash(root/f)==h,'code bytes '+f)


def receipt(v3,cid,pin):
    body=v3.base.comment(cid)
    require(digest(body.encode())==pin,'receipt byte drift')
    return body


def check_admission(v3,cid,plan_pin):
    old=v3.admit(PRIOR_ID)
    require(old['files']==V3_FILES,'V3 authority closure')
    body=v3.base.comment(cid)
    require(body.startswith(LABEL),'exact V4 admission')
    a=json.loads(body[len(LABEL):])
    require(a['schema']=='r38-r2-l01-grouped-recovery/v4' and a['prior_admission']==PRIOR_ID
        and a['owner_id']==OWNER_ID and a['design_id']==DESIGN_ID,'V4 authority lineage')
    require(all(a[k]==v for k,v in (EXPECTED|PINS).items()) and plan_pin==PLAN_CANONICAL,'V4 scope')
    require(all(a[k]==old[k] for k in ('training_seal','resource_plan_sha256','runtime_sha256',
        'lease_sha256','metric_sha256','metric_metadata_sha256','math_flags','resource_policy')),'scientific/host pins')
    owner=receipt(v3,OWNER_ID,a['owner_body_sha256'])
    design=receipt(v3,DESIGN_ID,a['design_body_sha256'])
    require('OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_ONE_SUCCESSOR_OWNER_AUTHORIZATION' in owner
        and 'OWNER_AUTHORIZATION_RECORDED_IMPLEMENTATION_REVIEW_PENDING' in owner,'owner exception')
    require('VERDICT=ACCEPT_SCOPED' in design and 'BOUNDED_SUCCESSOR_DESIGN=ACCEPT_SCOPED_ONE_SUCCESSOR_ONLY' in design,'accepted design')
    require(v3.base.branch(BRANCH)==a['head'] and v3.base.api('git/commits/'+a['head'])['tree']['sha']==a['tree'],'V4 branch drift')
    review=receipt(v3,a['review_id'],a['review_body_sha256'])
    require(REVIEW_LABEL in review and 'ROLE=INDEPENDENT_NON_IMPLEMENTER' in review
        and 'VERDICT=ACCEPT_SCOPED' in review and 'EXACT_HEAD='+a['head'] in review
        and 'EXACT_TREE='+a['tree'] in review,'V4 exact review')
    jit=receipt(v3,a['jit_id'],a['jit_body_sha256'])
    require(JIT_LABEL in jit and 'STATUS=PASS_SCOPED_SOURCE_CURRENTNESS_JIT' in jit
        and 'EXACT_HEAD='+a['head'] in jit and 'EXACT_TREE='+a['tree'] in jit,'source currentness/JIT')
    require(set(a['files'])==FILES and {x.name for x in CODE.iterdir()}==FILES,'V4 exact file closure')
    verify_files(CODE,a['files'])
    require(Path(__file__).resolve()==CODE/'successor_entry.py','canonical V4 entry')
    require(time.time()+11100<=EXPECTED['original_deadline_epoch'],'absolute remaining time')
    return a,digest(body.encode())


def controller(v3,cid,start,a,pin,p):
    from successor_boundary import canonical
    from successor_history import verify_v3_history
    from successor_journal import Journal,exclusive
    from successor_worker import paths
    from successor_backend import SourceBackend
    from successor_loop import run_remaining
    from dataclasses import asdict
    v3.base.cpu_boundary()
    out,ctrl=paths(v3)
    elapsed=lambda:EXPECTED['inherited_wall_seconds']+time.monotonic()-start
    def authority(c,plan):
        fresh,h=check_admission(v3,c,plan)
        require(fresh==a and h==pin,'admission drift')
        return h
    with (v3.base.OPS/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not out.exists() and not ctrl.exists(),'successor already consumed')
        history=verify_v3_history(v3,p,comment=v3.base.comment)
        raw=subprocess.check_output([str(v3.base.PYTHON),'-I','-B','-X',
            'pycache_prefix='+str(STAGE/'kv-no-pyc-v1'),str(V3_CODE/'grouped_recovery_v3.py'),'preflight'],timeout=240)
        pf=json.loads(raw)
        require(pf['requests']==192 and pf['cuda_initialized'] is False and pf['math_flags']==a['math_flags']
            and pf['metric_sha256']==a['metric_sha256'] and pf['runtime_sha256']==a['runtime_sha256']
            and pf['training_seal']==a['training_seal'] and pf['resource_plan_sha256']==a['resource_plan_sha256'],'CPU preflight identity')
        v3.base.cpu_boundary()
        require(authority(cid,PLAN_CANONICAL)==pin,'pre-entry authority')
        # No new root or lease while resource admission is unavailable.
        wait_deadline=time.monotonic()+v3.WAIT_CAP
        v3.wait_admissible(elapsed,66,66,270,3890,65,EXPECTED['original_deadline_epoch'],wait_deadline=wait_deadline)
        v3.base.snapshot()
        journal=None; backend=None
        try:
            journal=Journal(ctrl,history['request66'],history['identity66'],admission_sha=pin)
            exclusive(ctrl/'preflight.json',canonical(pf))
            backend=SourceBackend(v3,journal,history,cid,authority,elapsed)
            # Preserve initial wait window; do not silently reset on open.
            backend.wait_key=(66,0);backend.wait_deadline=wait_deadline
            final=run_remaining(journal,p,plan_pin=PLAN_CANONICAL,backend=backend,elapsed=elapsed,now=time.time)
            exclusive(ctrl/'terminal.json',canonical(dict(status='ALL_192_RELEASED_PENDING_INDEPENDENT_QUALITY_REVIEW',
                counters=asdict(final),external=backend.ext,seal_chain_sha256=v3.sha(backend.seals),elapsed_seconds=elapsed())))
        except BaseException as exc:
            # Only record in a root newly created by this locked invocation.
            if ctrl.is_dir() and not (ctrl/'terminal.json').exists():
                exclusive(ctrl/'terminal.json',canonical(dict(status='HOLD_NO_REPLAY',
                    error_type=type(exc).__name__,last_accounted=None if journal is None else asdict(journal.state),
                    physical_roots=sorted(x.name for x in ctrl.iterdir() if x.is_dir()),
                    journal_attempts=len(list(ctrl.glob('*.attempt.json'))),
                    journal_seals=len(list(ctrl.glob('*.sealed.json'))),
                    external=None if backend is None else backend.ext,elapsed_seconds=elapsed(),
                    actual_unreconciled_work_requires_review=True)))
            raise


def main():
    start=time.monotonic()
    os.umask(0o077)
    require(sys.flags.isolated and sys.dont_write_bytecode and sys.flags.optimize==0
        and sys.pycache_prefix==str(STAGE/'kv-no-pyc-v1') and not Path(sys.pycache_prefix).exists(),'isolated interpreter')
    require(Path(__file__).resolve()==CODE/'successor_entry.py','canonical entry')
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('controller','worker'))
    parser.add_argument('cid',type=int);parser.add_argument('slot',type=int,nargs='?')
    args=parser.parse_args()
    verify_files(V3_CODE,V3_FILES)
    sys.path.insert(0,str(V3_CODE))
    import grouped_recovery_v3 as v3
    v3.base.api=v3.retry_get
    a,pin=check_admission(v3,args.cid,PLAN_CANONICAL)
    p=v3.config()
    require(v3.sha(p)==PLAN_CANONICAL,'canonical plan')
    sys.path.insert(0,str(CODE))
    if args.mode=='controller':
        require(args.slot is None,'controller slot')
        controller(v3,args.cid,start,a,pin,p)
    else:
        require(Path(sys.executable)==v3.base.PYTHON and args.slot is not None,'worker interpreter/slot')
        # A worker cannot start without an active controller lock.
        with (v3.base.OPS/'controller.lock').open('r') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise ValueError('no active controller')
            from successor_worker import worker
            worker(v3,p,args.cid,args.slot,a,pin)


if __name__=='__main__':main()
