"""Compose EL03 prepared components in one bounded worker.

No CLI, dispatch, admission issuer, or resource-release authority. An external
controller must authenticate the exact worker bundle, independent JIT and live
lease. Use a fresh isolated process; terminate it on any incomplete attempt.
"""
import importlib
import sys
import time
from pathlib import Path
from fit_witness_input import bind_rows,validate_plan,valid_digest,need,canon,sha
from bounded_witness_run import durable_json,run_bound_rows
from packed_entry import pin_file,load_packed
from bridge_checkpoint import read_bridge
from frozen_bridge import freeze_bridge
from four_arm_witness import four_arm_witness
from arm_meter import EXPECTED

FIT_SOURCE_SHA='9ec5619ffef6016c844063453828432110c3b3275cdf2738dde50915437155d4'

def fit_only(stage,source):
    source=pin_file(source,FIT_SOURCE_SHA)
    need(source.name=='prepare_inputs.py' and 'prepare_inputs' not in sys.modules,'fresh exact fit verifier')
    sys.path.insert(0,str(source.parent))
    try:
        mod=importlib.import_module('prepare_inputs')
        need(Path(mod.__file__).resolve()==source,'fit verifier origin')
        _,contract,fit,*tail=mod.prepare(Path(stage),include_eval=False)
        need(tail==[None,None,None,None],'fit-only outputs')
        return contract,fit
    finally:
        sys.path.pop(0)

def validate_bundle(bundle):
    need(type(bundle) is dict and set(bundle)=={'plan','plan_sha256','required_context','fit_stage','fit_source','assets','bridge','reserved_limit_mib'},'worker bundle schema')
    plan=bundle['plan']
    need(validate_plan(plan)==bundle['plan_sha256'],'plan identity')
    ctx=bundle['required_context']
    need(type(ctx) is int and 2<=ctx<=plan['max_context'] and max(x['tokens'] for x in plan['rows'])>=ctx,'required context not covered')
    b=bundle['bridge']
    need(type(b) is dict and set(b)=={'path','sha256','plan_sha256','arm'},'bridge schema')
    need(b['arm']=='L3_LOOP' and b['plan_sha256']==plan['source_plan_sha256'] and valid_digest(b['sha256']),'bridge identity')
    need(type(bundle['reserved_limit_mib']) is int and 0<bundle['reserved_limit_mib']<=15000,'reserved limit')
    return sha(canon(bundle))

def run_worker(bundle,*,expected_bundle_sha256,authenticate,lease_check,deadline_monotonic,output):
    """Return only worker-level completion metadata; external release is mandatory."""
    need(callable(authenticate) and authenticate() is True,'external admission missing')
    need(callable(lease_check) and lease_check() is True,'live lease missing')
    need(time.monotonic()<deadline_monotonic,'deadline')
    bh=validate_bundle(bundle)
    need(bh==expected_bundle_sha256,'reviewed bundle mismatch')
    out=Path(output)
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    durable_json(out/'attempt.json',dict(status='RESERVED_NO_REPLAY',bundle_sha256=bh,plan_sha256=bundle['plan_sha256']))
    model=bridge=guard=None
    phase='fit'
    def live():
        need(time.monotonic()<deadline_monotonic and lease_check() is True,'lease/deadline lost')
        return authenticate() is True
    try:
        need(live(),'admission drift')
        contract,fit=fit_only(bundle['fit_stage'],bundle['fit_source'])
        ph,rows=bind_rows(bundle['plan'],contract,fit)
        need(ph==bundle['plan_sha256'],'fit binding')
        del rows
        phase='bridge'
        need(live(),'admission drift')
        b=bundle['bridge']
        state=read_bridge(b['path'],sha256=b['sha256'],plan_sha256=b['plan_sha256'],arm=b['arm'])
        phase='model'
        model,decode,guard=load_packed(bundle['assets'],authenticate=live,lease_check=lease_check,
            reserved_limit_mib=bundle['reserved_limit_mib'],deadline_monotonic=deadline_monotonic)
        bridge=freeze_bridge(state,device=model.emb.device)
        del state
        guard()
        phase='witness'
        arm_root=out/'arms';arm_root.mkdir(mode=0o700)
        index=0
        def witness(ids,start,**kw):
            nonlocal index
            seen=[]
            def arm_event(arm,event,result):
                need(live(),'admission drift')
                need(arm in EXPECTED,'arm identity')
                if event=='attempt':
                    need(len(seen)<8 and len(seen)%2==0 and arm==list(EXPECTED)[len(seen)//2],'arm attempt order')
                    durable_json(arm_root/f'{index:03d}.{arm}.attempt.json',dict(row=index,arm=arm,status='RESERVED_NO_REPLAY'))
                else:
                    need(event=='result' and seen[-1:]==[(arm,'attempt')],'arm result order')
                    m=result['measurement'];r=m['resource']
                    need(m['resource_scope']=='ARM_CUDA_PEAK' and m['operations']==EXPECTED[arm] and r is not None,'actual arm measurement')
                    need(0<r['peak_allocated_mib']<=r['peak_reserved_mib']<=bundle['reserved_limit_mib'] and m['wall_seconds']>0,'arm resource bound')
                    durable_json(arm_root/f'{index:03d}.{arm}.result.json',dict(row=index,arm=arm,witness=result))
                seen.append((arm,event))
            result=four_arm_witness(model,bridge,decode,ids,start,baseline_hidden=lambda t:model.hidden(t,grad=False),arm_event=arm_event,**kw)
            need(seen==[(arm,event) for arm in EXPECTED for event in ('attempt','result')],'arm receipt coverage')
            index+=1
            return result
        completed=run_bound_rows(bundle['plan'],contract,fit,expected_plan_sha256=ph,authenticate=live,
            check_resource=guard,witness=witness,output=out/'rows')
        metrics=guard.overall()
        need(live(),'admission drift after witness')
        # A worker cannot attest its own external process/lease release.
        terminal=dict(status='COMPUTE_COMPLETE_RELEASE_UNVERIFIED',bundle_sha256=bh,completed_rows=completed,
            observed_max_context=max(x['tokens'] for x in bundle['plan']['rows']),resource=metrics,
            optimizer_updates=0,free_generation_requests=0,release_verified=False)
        durable_json(out/'terminal.json',terminal)
        return terminal
    except Exception as e:
        durable_json(out/'terminal.json',dict(status='HOLD_NO_REPLAY',bundle_sha256=bh,phase=phase,
            error_type=type(e).__name__,release_verified=False))
        raise
    finally:
        del model,bridge,guard
