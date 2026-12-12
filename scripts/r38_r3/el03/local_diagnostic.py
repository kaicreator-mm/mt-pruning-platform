"""Gateway-started, local-only, bounded cache diagnosis. No GitHub runtime access."""
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path('/home/cc/.cache/mt-pruning')
OLD=ROOT/'r38-r3-el03-executable-v7-deadline'
OLD_TICKET=ROOT/'r38-r3-el03-v7-7654926551-once-ticket.json'
OLD_SHA='912380e28513ac29629019e073e335d362511d3608cf8d8eea55bf751e808e44'
BATCH='r38-r3-el03-local-cache-diagnostic-01'
HOLDER='r38-r3-el03-local-controller'
OUT=ROOT/BATCH
UNIT='el03-local-cache-diagnostic-01'
sys.path.insert(0,str(OLD))
import live_entry as l
from packed_entry import pin_file,digest,need
from bounded_witness_run import durable_json
from admission_wait import wait_gate
from refusal_collect import history_snapshot,no_unit_or_worker
from fit_witness_input import bind_rows
IDENT=dict(batch=BATCH,unit=BATCH,holder=HOLDER)
def local_contract(script_sha):
    pin_file(Path(__file__).resolve(),script_sha)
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
    resource=wait_gate(l,deadline,lambda e:print(json.dumps(e,sort_keys=True),flush=True))
    need(time.monotonic()<deadline,'admission expired')
    OUT.mkdir(mode=0o700,exist_ok=False)
    durable_json(OUT/'attempt.json',dict(status='RESERVED_NO_REPLAY',batch=BATCH,script_sha256=script_sha,bundle_sha256=bh,scope='one admitted fit row, SINGLE cache diagnosis only, no optimizer/free generation',resource=resource,execution='gateway_local_only'))
    rc=None
    try:
        need(time.monotonic()<deadline,'admission expired before wrapper')
        cmd=[str(l.LEASE),'run','--holder',HOLDER,'--project','mt-pruning-platform','--batch',BATCH,'--kind','gpu','--max-minutes','120','--unit',BATCH,'--hold-akg-lock','--','/usr/bin/timeout','--signal=TERM','--kill-after=10s','900s',str(l.WORKER_PYTHON),'-B',str(Path(__file__).resolve()),'worker','--sha256',script_sha]
        rc=subprocess.run(cmd).returncode
        lines=l.HISTORY.read_bytes().splitlines()
        relevant=[x.decode() for x in lines if ('"batch":"'+BATCH+'"').encode() in x]
        release=l.matching_release(IDENT,relevant)
        status=dict(status='LOCAL_DIAGNOSTIC_COMPLETE' if rc==0 else 'LOCAL_DIAGNOSTIC_FAILED_NO_REPLAY',return_code=rc,release=release,history=relevant)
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
    deadline=time.monotonic()+870
    def live():return l.lease_live(IDENT) and time.monotonic()<deadline
    out=OUT/'worker';out.mkdir(mode=0o700,exist_ok=False)
    durable_json(out/'attempt.json',dict(status='RESERVED_NO_REPLAY',bundle_sha256=bh,rows=1,optimizer_updates=0,free_generation_requests=0))
    phase='fit'
    try:
        contract,fit=fit_only(b['fit_stage'],b['fit_source'])
        ph,rows=bind_rows(b['plan'],contract,fit)
        row=rows[0];need(len(row['ids'])==253,'exact row')
        del rows,contract,fit
        phase='load'
        bridge=b['bridge']
        state=read_bridge(bridge['path'],sha256=bridge['sha256'],plan_sha256=bridge['plan_sha256'],arm=bridge['arm'])
        m,decode,guard=load_packed(b['assets'],authenticate=live,lease_check=lambda:l.lease_live(IDENT),reserved_limit_mib=15000,deadline_monotonic=deadline)
        br=freeze_bridge(state,device=m.emb.device);del state
        w=LoopWindow((3,3),'control').to(m.emb.device)
        phase='measure'
        def metric(a,z):
            d=(a.float()-z.float()).abs()
            need(bool(torch.isfinite(d).all()),'nonfinite comparison')
            return dict(max_abs=float(d.max()),mean_abs=float(d.mean()),rms=float(d.square().mean().sqrt()),above_0p002=int((d>.002).sum()),elements=d.numel())
        traces={};active=[''];handles=[]
        def hook(key):
            def capture(module,args,result):
                if active[0]:traces.setdefault(active[0],{})[key]=result[:,-1:].detach().float().cpu()
            return capture
        for i,block in enumerate(m.blocks):
            handles.append(block.n1.register_forward_hook(hook(str(i)+'.n1')))
            handles.append(block.n2.register_forward_hook(hook(str(i)+'.n2')))
        try:
            with torch.no_grad():
                t=torch.tensor(row['ids'],device=m.emb.device,dtype=torch.long)
                x=decode(m.emb[t].contiguous(),m.emb_kind).reshape(1,len(row['ids']),2048)
                active[0]='native_full';guard();ref=m.hidden(t.reshape(1,-1),grad=False)[:,-1:];rlog=m.logits(ref);guard()
                active[0]='loop_full';full=w(m,x,bridge=br,repeat=False,specialize=False)[:,-1:];flog=m.logits(full);guard()
                cache=CachedWindow(w,m,br,full_model=True,repeat=False,specialize=False,max_tokens=len(t))
                active[0]='cache_full';whole=cache.append(x)[:,-1:];wlog=m.logits(whole);guard();cache.reset()
                active[0]='';cache.append(x[:,:-1]);guard()
                active[0]='cache_split';inc=cache.append(x[:,-1:]);ilog=m.logits(inc);guard()
                pairs=[('native_full','loop_full',ref,full,rlog,flog),('loop_full','cache_full',full,whole,flog,wlog),('cache_full','cache_split',whole,inc,wlog,ilog),('loop_full','cache_split',full,inc,flog,ilog)]
                results={}
                for a,z,h1,h2,p1,p2 in pairs:
                    layer={k:metric(traces[a][k],traces[z][k]) for k in traces[a] if k in traces[z]}
                    results[a+'__'+z]=dict(hidden=metric(h1,h2),logits=metric(p1,p2),argmax_equal=bool(torch.equal(p1.argmax(-1),p2.argmax(-1))),layers=layer)
                result=dict(status='DIAGNOSTIC_ONLY',row_tokens=len(t),row_sha256=row['token_record_sha256'],plan_sha256=ph,bundle_sha256=bh,atol=.002,rtol=0,comparisons=results,resource=guard.overall(),optimizer_updates=0,free_generation_requests=0,formal_el03_pass=False)
                durable_json(out/'result.json',result)
                print(json.dumps({k:{a:v for a,v in r.items() if a!='layers'} for k,r in results.items()},sort_keys=True),flush=True)
        finally:
            for h in handles:h.remove()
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
    sys.exit(controller(x.sha256) if x.mode=='controller' else worker(x.sha256))
if __name__=='__main__':main()
