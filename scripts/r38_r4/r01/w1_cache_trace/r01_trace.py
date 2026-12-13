"""Gateway-started, local-only, bounded segmented research. No GitHub runtime access."""
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path('/home/cc/.cache/mt-pruning')
OLD=ROOT/'r38-r3-el03-executable-v7-deadline'
OLD_TICKET=ROOT/'r38-r3-el03-v7-7654926551-once-ticket.json'
OLD_SHA='912380e28513ac29629019e073e335d362511d3608cf8d8eea55bf751e808e44'
BATCH='r38-r4-r01-cache-trace-v1-01'
HOLDER='r38-r3-el03-local-controller'
OUT=ROOT/BATCH
UNIT='el03-r38-r4-w1-cache-trace-v1'
sys.path.insert(0,str(OLD))
import live_entry as l
from packed_entry import pin_file,digest,need
from bounded_witness_run import durable_json
from admission_wait import wait_gate,snapshot
from recovery_policy import TransientReadError
from refusal_collect import history_snapshot,no_unit_or_worker
from fit_witness_input import bind_rows
IDENT=dict(batch=BATCH,unit=BATCH,holder=HOLDER)
def local_contract(script_sha):
    pin_file(Path(__file__).resolve(),script_sha)
    pin_file(ROOT/'r38-r4-local-handoff-v1/receipt.json','ae18f0040bab43e016c29b7ea50cfbd2af651f1c93d5e7e2dc47fa1cd8c21580')
    pin_file(Path(__file__).with_name('traced_cache.py'),'19cbae080331d7f622484acda1d87723abc39b3d5403b3a7b2fc226be97733ca')
    pin_file(Path(__file__).with_name('technical_panel.py'),'30997cb7503752ff55a6ed6c27c9f19083d282b0c0cb9e1fcb08a11312454295')
    pin_file(Path(__file__).with_name('trace_analysis.py'),'98739f175a13b579c5dada64cb68e323d7ad09836f22b7a188accbf5fd02f719')
    pin_file(OLD/'cached_window.py','9b4da2bbcaffd80b6fc8dafca281356c6087cd399fcbe8e04fe550172a7a70cc')
    t=l.validate_ticket(l.read_json(pin_file(OLD_TICKET,OLD_SHA)))
    need(l.verify_stage(t),'local source pins')
    # Old ticket is immutable source/data identity only, not runtime authorization.
    return t['bundle'],t['bundle_sha256']
def controller(script_sha):
    l.check_interpreter('controller')
    need('/'+UNIT+'.service' in Path('/proc/self/cgroup').read_text(),'persistent controller unit')
    b,bh=local_contract(script_sha)
    need(not os.path.lexists(OUT),'existing diagnostic; no replay')
    no_unit_or_worker(IDENT,OUT/'worker')
    need(BATCH.encode() not in history_snapshot(l.HISTORY)[1],'prior diagnostic history')
    deadline=time.monotonic()+900
    def record(e):print(json.dumps(e,sort_keys=True),flush=True)
    def probe():
        try:return snapshot(l)
        except json.JSONDecodeError as exc:
            # Unknown status must never grant admission. Retry only the read,
            # within the original bounded deadline; shared wrapper still owns locks.
            raise TransientReadError('resource status JSON unreadable: '+str(exc)) from exc
    resource=wait_gate(l,deadline,record,probe=probe)
    need(time.monotonic()<deadline,'admission expired')
    OUT.mkdir(mode=0o700,exist_ok=False)
    durable_json(OUT/'attempt.json',dict(status='RESERVED_NO_REPLAY',batch=BATCH,script_sha256=script_sha,bundle_sha256=bh,scope='R4 R01 FP32 per-visit trace, split/rewind parity, four fit-only technical rows',resource=resource,execution='gateway_local_only'))
    rc=None
    try:
        need(time.monotonic()<deadline,'admission expired before wrapper')
        cmd=[str(l.LEASE),'run','--holder',HOLDER,'--project','mt-pruning-platform','--batch',BATCH,'--kind','gpu','--max-minutes','120','--unit',BATCH,'--hold-akg-lock','--','/usr/bin/timeout','--signal=TERM','--kill-after=10s','1800s',str(l.WORKER_PYTHON),'-B',str(Path(__file__).resolve()),'worker','--sha256',script_sha]
        rc=subprocess.run(cmd).returncode
        lines=l.HISTORY.read_bytes().splitlines()
        relevant=[x.decode() for x in lines if ('"batch":"'+BATCH+'"').encode() in x]
        release=l.matching_release(IDENT,relevant)
        status=dict(status='LOCAL_RESEARCH_TERMINAL' if rc==0 else 'LOCAL_RESEARCH_FAILED_NO_REPLAY',return_code=rc,release=release,history=relevant)
        if (OUT/'worker/result.json').is_file():status['result_sha256']=digest(OUT/'worker/result.json')
        durable_json(OUT/'terminal.json',status)
        return rc
    except Exception as exc:
        durable_json(OUT/'terminal.json',dict(status='HOLD_NO_REPLAY',return_code=rc,error_type=type(exc).__name__,reason=str(exc)))
        raise
def worker(script_sha):
    l.check_interpreter('worker')
    b,bh=local_contract(script_sha)
    need(l.lease_live(IDENT),'live shared lease')
    l.check_gpu_capacity()
    import torch
    from technical_worker import fit_only,validate_bundle
    need(validate_bundle(b)==bh,"local bundle")
    from packed_entry import load_packed
    from bridge_checkpoint import read_bridge
    from frozen_bridge import freeze_bridge
    from loop_window import LoopWindow
    from cached_window import CachedWindow
    from traced_cache import TracedCachedWindow
    from technical_panel import choose
    from trace_analysis import analyze
    deadline=time.monotonic()+1770
    def live():return l.lease_live(IDENT) and time.monotonic()<deadline
    out=OUT/'worker';out.mkdir(mode=0o700,exist_ok=False)
    durable_json(out/'attempt.json',dict(status='RESERVED_NO_REPLAY',bundle_sha256=bh,rows=4,optimizer_updates=0,free_generation_requests=0))
    phase='fit'
    try:
        contract,fit=fit_only(b['fit_stage'],b['fit_source'])
        rows=choose(ROOT,b,contract,fit)
        durable_json(out/'panel.json',dict(rows=[dict(token_record_sha256=r['token_record_sha256'],direction=r.get('direction','prior_witness'),tokens=len(r['ids'])) for r in rows],scope='CORE_LIMITED_TECHNICAL_ONLY'))
        del contract,fit
        phase='load'
        bridge=b['bridge']
        state=read_bridge(bridge['path'],sha256=bridge['sha256'],plan_sha256=bridge['plan_sha256'],arm=bridge['arm'])
        m,decode,guard=load_packed(b['assets'],authenticate=live,lease_check=lambda:l.lease_live(IDENT),reserved_limit_mib=15000,deadline_monotonic=deadline)
        br=freeze_bridge(state,device=m.emb.device);del state
        # Research-only full FP32 arithmetic reference, temporary cast per dense
        # projection; original packed weights remain frozen and unchanged.
        import torch.nn.functional as F
        dense_cls=type(m.blocks[0].q)
        def fp32_dense(self,x):
            need(not self.adapt,'frozen dense')
            return F.linear(x,self.weight.to(x.dtype))
        dense_cls.forward=fp32_dense
        w=LoopWindow((3,3),'control').to(m.emb.device)
        phase='measure'
        def metric(a,z):
            d=(a.float()-z.float()).abs()
            need(bool(torch.isfinite(d).all()),'nonfinite comparison')
            return dict(max_abs=float(d.max()),mean_abs=float(d.mean()),rms=float(d.square().mean().sqrt()),above_0p002=int((d>.002).sum()),elements=d.numel())
        results=[]
        def trace_diff(a,z):
            need(list(a)==list(z),'trace order/visits')
            result=[]
            for key,x in a.items():
                y=z[key]
                rec=dict(layer=key[0],visit=key[1],metrics={n:metric(x[n],y[n]) for n in ('input','attention_residual','normalized','output')})
                if 'ids' in x:
                    ids1=x['ids'].tolist();ids2=y['ids'].tolist()
                    m1=dict(zip(ids1,x['weights'].tolist()));m2=dict(zip(ids2,y['weights'].tolist()))
                    rec.update(route_set_equal=set(ids1)==set(ids2),route_overlap=len(set(ids1)&set(ids2)),weight_max_abs=max(abs(m1.get(i,0)-m2.get(i,0)) for i in set(m1)|set(m2)),margin_full=x['margin8_9_single_row'],margin_other=y['margin8_9_single_row'])
                result.append(rec)
            return result
        with torch.no_grad():
            for ri,row in enumerate(rows):
                t=torch.tensor(row['ids'],device=m.emb.device,dtype=torch.long)
                x=decode(m.emb[t].contiguous(),m.emb_kind,dtype=torch.float32).reshape(1,len(row['ids']),2048)
                for repeat in (False,True):
                    need(live(),'lease/deadline')
                    base=CachedWindow(w,m,br,full_model=True,repeat=repeat,specialize=False,max_tokens=len(t))
                    ref=m.logits(base.append(x)[:,-1:]);guard()
                    base.reset();base.append(x[:,:-1]);refsplit=m.logits(base.append(x[:,-1:]));guard();del base
                    cache=TracedCachedWindow(w,m,br,full_model=True,repeat=repeat,specialize=False,max_tokens=len(t))
                    start=time.monotonic();full=m.logits(cache.append(x)[:,-1:]);guard()
                    full_trace=dict(cache.trace);full_seconds=time.monotonic()-start
                    cache.reset();cache.trace.clear();start=time.monotonic()
                    cache.append(x[:,:-1]);cache.trace.clear()
                    split=m.logits(cache.append(x[:,-1:]));guard();split_seconds=time.monotonic()-start
                    split_trace=dict(cache.trace)
                    obs_full=metric(ref,full);obs_split=metric(refsplit,split)
                    observer={'max_abs':max(obs_full['max_abs'],obs_split['max_abs']),'full':obs_full,'split':obs_split}
                    observer_argmax=bool(torch.equal(ref.argmax(-1),full.argmax(-1)) and torch.equal(refsplit.argmax(-1),split.argmax(-1)))
                    if observer['max_abs']>.002 or not observer_argmax:
                        rec=dict(row_sha256=row['token_record_sha256'],row_tokens=len(t),repeat=repeat,observer_parity=observer,observer_argmax=observer_argmax,status='HOLD_OBSERVER_DRIFT')
                        durable_json(out/f'{ri:02d}-{int(repeat)}.result.json',rec);results.append(rec);del cache;continue
                    cache.rewind(len(t)-1);cache.trace.clear()
                    replay=m.logits(cache.append(x[:,-1:]));guard();replay_trace=dict(cache.trace)
                    rec=dict(row_sha256=row['token_record_sha256'],row_tokens=len(t),repeat=repeat,observer_parity=observer,observer_argmax=observer_argmax,full_split=metric(full,split),split_rewind_replay=metric(split,replay),full_split_argmax=bool(torch.equal(full.argmax(-1),split.argmax(-1))),rewind_argmax=bool(torch.equal(split.argmax(-1),replay.argmax(-1))),per_visit=trace_diff(full_trace,split_trace),rewind_per_visit=trace_diff(split_trace,replay_trace),full_seconds=full_seconds,split_seconds=split_seconds,resource=guard.overall())
                    rec['analysis']=analyze(rec)
                    durable_json(out/f'{ri:02d}-{int(repeat)}.result.json',rec)
                    results.append({k:v for k,v in rec.items() if k not in ('per_visit','rewind_per_visit')})
                    del cache
        result=dict(status='R4_R01_CAUSAL_TRACE_DIAGNOSTIC_ONLY',atol=.002,rows=4,comparisons=results,optimizer_updates=0,free_generation_requests=0,formal_r01_pass=False,resource=guard.overall(),interpretation='Route changes and stage-local divergence are observations, not causal proof; margins re-evaluated on last row only.')
        durable_json(out/'result.json',result)
        durable_json(out/'terminal.json',dict(status='DIAGNOSTIC_COMPUTE_COMPLETE',result_sha256=digest(out/'result.json'),release_verified=False))
        return 0
    except Exception as exc:
        durable_json(out/'terminal.json',dict(status='HOLD_NO_REPLAY',phase=phase,error_type=type(exc).__name__,reason=str(exc),release_verified=False))
        raise
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['controller','worker','check']);p.add_argument('--sha256',required=True);x=p.parse_args()
    os.umask(0o077)
    if x.mode=='check':
        b,h=local_contract(x.sha256);need(not os.path.lexists(OUT),'prior output');no_unit_or_worker(IDENT,OUT/'worker');print('LOCAL_CONTRACT_PASS',h);return
    if x.mode=='controller':
        end=time.monotonic()+16200
        while any(subprocess.check_output(['systemctl','--user','show',unit+'.service','-p','ActiveState','--value'],text=True,timeout=15).strip() in ('active','activating','deactivating','reloading') for unit in ('el03-r38-r4-w1-memory-v1','el03-r38-r4-w1-loop-v1')):
            need(time.monotonic()<end,'predecessor wait expired');time.sleep(15)
        sys.exit(controller(x.sha256))
    sys.exit(worker(x.sha256))
if __name__=='__main__':main()
