"""Isolated, bounded actual forced-prefix candidate qualification.
Requires explicit exact controller authorization before any CUDA/model load.
No free generation, optimizer steps, held requests or raw text output.
"""
import argparse,json,sys,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_packed import validate_lease,model_load,embed,mem,hash_file,durable_json,contiguous_receipts
from prepare_inputs import prepare,PLAN,ROLE
from matched_loop import WindowAdapter,window_forward
from packed_kv_candidate import PackedKVSession
from qualification_plan import build
import torch

def run(args):
    scope=json.loads(args.scope.read_text())
    auth=json.loads(args.authority.read_text())
    assert scope['status']=='PROPOSED_NOT_AUTHORIZED_NOT_RUN'
    assert auth['status']=='EXACT_INDEPENDENT_SCOPE_ACCEPTED_CONTROLLER_AUTHORIZED'
    assert auth['scope_sha256']==hash_file(args.scope) and auth['driver_sha256']==hash_file(Path(__file__))
    assert auth['candidate_sha256']==hash_file(Path(__file__).with_name('packed_kv_candidate.py'))
    assert auth['trainer_sha256']==hash_file(Path(__file__).resolve().parents[1]/'run_packed.py')
    assert auth['plan_sha256']==PLAN and auth['role_sha256']==ROLE
    assert auth['independent_receipt'] and auth['controller_receipt']
    p,c,fit,*_=prepare(args.stage,include_eval=False)
    assert scope==build(p,c)
    arms={a['id']:a for a in p['arms']}
    pins=auth['checkpoint_pins']
    assert set(pins)=={a['id'] for a in p['arms'] if a['updates']}
    for k,v in pins.items():
        d=args.stage/'runs'/k
        assert len(contiguous_receipts(d,arms[k]))==2
        assert hash_file(d/'02.pt')==v['checkpoint_sha256']
        assert hash_file(d/'02.result.json')==v['result_sha256']
    lease=validate_lease(args.batch)
    out=args.output
    out.mkdir(mode=0o700,parents=False,exist_ok=False)
    durable_json(out/'attempt.json',dict(scope_sha256=hash_file(args.scope),authority_sha256=hash_file(args.authority),lease=lease))
    m,decode,path=model_load(c)
    torch.cuda.reset_peak_memory_stats()
    calls={'full':0,'cached':0,'comparisons':0}
    def timed(f):
        torch.cuda.synchronize();t=time.monotonic();y=f();torch.cuda.synchronize()
        return y,time.monotonic()-t
    def logits(h):
        return m.logits(h[:,-1:]).float()
    def embedding(ids):
        return embed(m,decode,ids)[1]
    def compare(ref,cand,label,rows):
        calls['comparisons']+=1
        assert calls['comparisons']<=scope['max_comparisons']
        finite=bool(torch.isfinite(ref).all() and torch.isfinite(cand).all())
        delta=float((ref-cand).abs().max()) if finite else None
        same=bool(torch.equal(ref.argmax(-1),cand.argmax(-1))) if finite else False
        passed=finite and same and delta<=scope['abs_logit_max']
        rows.append(dict(kind=label,max_abs_logit=delta,same_argmax=same,finite=finite,pass_gate=passed))
        return passed
    with torch.no_grad():
        for k in scope['arms']:
            arm=arms[k];adapter=None
            if arm['updates']:
                adapter=WindowAdapter().cuda()
                state=torch.load(args.stage/'runs'/k/'02.pt',map_location='cpu',weights_only=True)
                assert state['arm']==k and state['update']==2 and state['plan_sha256']==PLAN
                adapter.load_state_dict(state['adapter']);adapter.eval()
            for q in scope['fit']:
                data=fit[q['group']];n=q['prompt_length'];ids=data['ids']
                assert data['start']==n and data['token_record_sha256']==q['token_record_sha256']
                session=PackedKVSession(m,adapter,arm,max_context=scope['max_context'])
                refs=[];rows=[];full_seconds=0.;cached_seconds=0.;work=[];passed=True
                def append(part):
                    calls['cached']+=1;assert calls['cached']<=scope['max_cached_appends']
                    obs={}
                    h=session.append(embedding(part),obs);work.append(obs)
                    return logits(h)
                for i in range(4):
                    calls['full']+=1;assert calls['full']<=scope['max_full_forwards']
                    ref,dt=timed(lambda:logits(window_forward(m,embedding(ids[:n+i]),adapter,arm)))
                    refs.append(ref);full_seconds+=dt
                    cand,dt=timed(lambda:append(ids[:n] if i==0 else ids[n+i-1:n+i]))
                    cached_seconds+=dt
                    if not compare(ref,cand,'main_'+str(i),rows):
                        passed=False;break
                if passed:
                    session.rewind(n+1)
                    passed=compare(refs[2],append(ids[n+1:n+2]),'rewind',rows)
                if passed:
                    session.reset()
                    # Split first prompt into two nonempty chunks; first partial
                    # output is not used as a generated token or reference result.
                    append(ids[:n//2])
                    passed=compare(refs[0],append(ids[n//2:n]),'split_reset',rows)
                record=dict(arm=k,group=q['group'],direction=q['direction'],pass_gate=passed,comparisons=rows,
                    main_full_seconds=full_seconds,main_cached_seconds=cached_seconds,work=work,memory=mem(),
                    total_calls=dict(calls),no_generated_tokens=True)
                durable_json(out/(k+'-'+q['direction']+'.json'),record)
                print(json.dumps(record,sort_keys=True),flush=True)
                if not passed:
                    durable_json(out/'terminal.json',dict(status='HOLD_NUMERICAL_OR_ARGMAX_MISMATCH',calls=calls,model_execution='FORCED_PREFIX_ONLY',generation_requests=0,optimizer_updates=0))
                    raise SystemExit(2)
                del refs,session
            del adapter
    assert hash_file(path)==p['base_sha256']
    assert calls==dict(full=scope['max_full_forwards'],cached=scope['max_cached_appends'],comparisons=scope['max_comparisons'])
    durable_json(out/'terminal.json',dict(status='PASS_PREFLIGHT_CHECKPOINT_PACKED_DIAGNOSTIC_ONLY',calls=calls,generation_requests=0,optimizer_updates=0,final_checkpoint_requalification_required=True))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for key in ('stage','scope','authority','output'):a.add_argument('--'+key,type=Path,required=True)
    a.add_argument('--batch',required=True)
    os.umask(0o077);run(a.parse_args())
