"""Isolated, bounded actual forced-prefix candidate qualification.
Requires explicit exact controller authorization before any CUDA/model load.
No free generation, optimizer steps, held requests or raw text output.
"""
import argparse,json,sys,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from admission import CODE,STAGE,OUT,SCOPE,REL,CAND,PLAN,ROLE,verify_live,require,hash_file,sha,reserve,durable
from runtime_identity import identity_bytes
from operation_ledger import OperationLedger

def run(controller_comment):
    require(Path(__file__).resolve()==CODE/(CAND+'qualify_packed_kv.py'),'noncanonical entrypoint')
    require(not OUT.exists(),'canonical execution already consumed')
    auth,receipt=verify_live(controller_comment)
    runtime=identity_bytes()
    require(sha(runtime)==auth['runtime_identity_sha256'],'runtime identity drift')
    current,current_receipt=verify_live(controller_comment)
    require(current==auth and current_receipt==receipt,'live admission changed')
    scope=json.loads((CODE/SCOPE).read_text())
    sys.path.insert(0,str(CODE/REL))
    from run_packed import validate_lease,model_load,embed,contiguous_receipts
    from prepare_inputs import prepare
    from matched_loop import WindowAdapter,window_forward
    from packed_kv_candidate import PackedKVSession
    from qualification_plan import build
    import torch
    lease=validate_lease(auth['batch'])
    p,c,fit,*_=prepare(STAGE,include_eval=False)
    assert scope==build(p,c)
    arms={a['id']:a for a in p['arms']}
    pins=auth['checkpoint_pins']
    assert set(pins)=={a['id'] for a in p['arms'] if a['updates']}
    for k,v in pins.items():
        d=STAGE/'runs'/k
        assert len(contiguous_receipts(d,arms[k]))==2
        assert hash_file(d/'02.pt')==v['checkpoint_sha256']
        assert hash_file(d/'02.result.json')==v['result_sha256']
    out=reserve(receipt,lease)
    load_peak=None
    ledger=None
    phase='load'
    def snapshot(check=True):
        if not torch.cuda.is_initialized():return {'cuda_initialized':False}
        if check:torch.cuda.synchronize()
        r=dict(peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        if check:require(r['peak_reserved_mib']<=scope['max_reserved_mib'],'observed memory gate')
        return r
    try:
        durable(out/'runtime-identity.json',json.loads(runtime))
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        snapshot()
        m,decode,path=model_load(c)
        load_peak=snapshot()
        durable(out/'load-resource.json',load_peak)
        ledger=OperationLedger(out,{'full':scope['max_full_forwards'],'cached':scope['max_cached_appends'],'comparisons':scope['max_comparisons']},snapshot)
        calls=ledger.calls
        phase='diagnostic'
        def timed(f):
            torch.cuda.synchronize();t=time.monotonic();y=f();torch.cuda.synchronize()
            return y,time.monotonic()-t
        def logits(h):
            return m.logits(h[:,-1:]).float()
        def embedding(ids):
            return embed(m,decode,ids)[1]
        def compare_inner(ref,cand,label,rows):
            finite=bool(torch.isfinite(ref).all() and torch.isfinite(cand).all())
            delta=float((ref-cand).abs().max()) if finite else None
            same=bool(torch.equal(ref.argmax(-1),cand.argmax(-1))) if finite else False
            passed=finite and same and delta<=scope['abs_logit_max']
            rows.append(dict(kind=label,max_abs_logit=delta,same_argmax=same,finite=finite,pass_gate=passed))
            return passed
        def compare(ref,cand,label,rows):
            return ledger.call("comparisons",label,lambda:compare_inner(ref,cand,label,rows))
        with torch.no_grad():
            for k in scope['arms']:
                arm=arms[k];adapter=None
                if arm['updates']:
                    adapter=WindowAdapter().cuda()
                    state=torch.load(STAGE/'runs'/k/'02.pt',map_location='cpu',weights_only=True)
                    assert state['arm']==k and state['update']==2 and state['plan_sha256']==PLAN
                    adapter.load_state_dict(state['adapter']);adapter.eval()
                snapshot()
                for q in scope['fit']:
                    data=fit[q['group']];n=q['prompt_length'];ids=data['ids']
                    assert data['start']==n and data['token_record_sha256']==q['token_record_sha256']
                    session=PackedKVSession(m,adapter,arm,max_context=scope['max_context'])
                    refs=[];rows=[];full_seconds=0.;cached_seconds=0.;work=[];passed=True
                    def append_inner(part):
                        obs={}
                        h=session.append(embedding(part),obs);work.append(obs)
                        return logits(h)
                    def append(part,measure=False):
                        return ledger.call("cached",k+":"+q["direction"]+":append",lambda:timed(lambda:append_inner(part)) if measure else append_inner(part))
                    for i in range(4):
                        ref,dt=ledger.call('full',k+':'+q['direction']+':'+str(i),lambda:timed(lambda:logits(window_forward(m,embedding(ids[:n+i]),adapter,arm))))
                        refs.append(ref);full_seconds+=dt
                        cand,dt=append(ids[:n] if i==0 else ids[n+i-1:n+i],measure=True)
                        cached_seconds+=dt
                        if not compare(ref,cand,'main_'+str(i),rows):
                            passed=False;break
                    if passed:
                        session.rewind(n+1);snapshot()
                        passed=compare(refs[2],append(ids[n+1:n+2]),'rewind',rows)
                    if passed:
                        session.reset();snapshot()
                        # Split first prompt into two nonempty chunks; first partial
                        # output is not used as a generated token or reference result.
                        append(ids[:n//2])
                        passed=compare(refs[0],append(ids[n//2:n]),'split_reset',rows)
                    record=dict(arm=k,group=q['group'],direction=q['direction'],pass_gate=passed,comparisons=rows,
                        main_full_seconds=full_seconds,main_cached_seconds=cached_seconds,work=work,memory=snapshot(),
                        total_calls=dict(calls),no_generated_tokens=True)
                    durable(out/(k+'-'+q['direction']+'.json'),record)
                    print(json.dumps(record,sort_keys=True),flush=True)
                    if not passed:
                        durable(out/'terminal.json',dict(status='HOLD_NUMERICAL_OR_ARGMAX_MISMATCH',calls=calls,load_peak=load_peak,memory=snapshot(),lease=lease,model_execution='FORCED_PREFIX_ONLY',generation_requests=0,optimizer_updates=0))
                        raise SystemExit(2)
                    del refs,session
                del adapter
        assert hash_file(path)==p['base_sha256']
        assert calls==dict(full=scope['max_full_forwards'],cached=scope['max_cached_appends'],comparisons=scope['max_comparisons'])
        durable(out/'terminal.json',dict(status='PASS_PREFLIGHT_CHECKPOINT_PACKED_DIAGNOSTIC_ONLY',calls=calls,load_peak=load_peak,memory=snapshot(),lease=lease,generation_requests=0,optimizer_updates=0,final_checkpoint_requalification_required=True))
    except BaseException as exc:
        if not (out/'terminal.json').exists():
            try:resource=snapshot(False)
            except BaseException:resource={'status':'UNAVAILABLE'}
            durable(out/'terminal.json',dict(status='HOLD_EXECUTION_FAILURE_NO_REPLAY',phase=phase,operation=ledger.phase if ledger else None,calls=ledger.calls if ledger else {},load_peak=load_peak,memory=resource,lease=lease,error_type=type(exc).__name__,generation_requests=0,optimizer_updates=0))
        raise

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--controller-comment',type=int,required=True)
    os.umask(0o077)
    run(parser.parse_args().controller_comment)
