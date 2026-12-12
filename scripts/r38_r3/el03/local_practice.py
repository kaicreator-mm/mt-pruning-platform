"""Gateway-started, local-only, bounded segmented research. No GitHub runtime access."""
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path('/home/cc/.cache/mt-pruning')
OLD=ROOT/'r38-r3-el03-executable-v7-deadline'
OLD_TICKET=ROOT/'r38-r3-el03-v7-7654926551-once-ticket.json'
OLD_SHA='912380e28513ac29629019e073e335d362511d3608cf8d8eea55bf751e808e44'
BATCH='r38-r3-local-practice-v2-03'
HOLDER='r38-r3-el03-local-controller'
OUT=ROOT/BATCH
UNIT='el03-local-practice-v2-controller'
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
    durable_json(OUT/'attempt.json',dict(status='RESERVED_NO_REPLAY',batch=BATCH,script_sha256=script_sha,bundle_sha256=bh,scope='layer0 split precision diagnosis and independent two-arm full-prefix microtraining, 2 admitted rows, max4 updates, no free generation',resource=resource,execution='gateway_local_only'))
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
    need(l.lease_live(IDENT),'live shared lease');l.check_gpu_capacity()
    import torch
    import torch.nn.functional as F
    from technical_worker import fit_only,validate_bundle
    from packed_entry import load_packed
    from bridge_checkpoint import read_bridge
    from frozen_bridge import freeze_bridge
    from loop_window import LoopWindow
    from four_arm_witness import ParallelWitnessBridge
    from el03_zero_update import storage
    need(validate_bundle(b)==bh,'local bundle')
    deadline=time.monotonic()+1770
    def live():return l.lease_live(IDENT) and time.monotonic()<deadline
    out=OUT/'worker';out.mkdir(mode=0o700,exist_ok=False)
    durable_json(out/'attempt.json',dict(status='RESERVED_NO_REPLAY',bundle_sha256=bh,rows=2,optimizer_cap=4,free_generation_requests=0,scope='RESEARCH_ONLY_FULL_PREFIX_NOT_EL03_EL04_ACCEPTANCE'))
    phase='fit';done={};updates=0
    def metric(a,z):
        d=(a.float()-z.float()).abs()
        need(bool(torch.isfinite(d).all()),'nonfinite metric')
        return dict(max_abs=float(d.max()),mean_abs=float(d.mean()),rms=float(d.square().mean().sqrt()),above_0p002=int((d>.002).sum()),elements=d.numel())
    def save_checkpoint(path,w,opt,step):
        with path.open('xb') as f:
            torch.save(dict(step=step,model=w.state_dict(),optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),f)
            f.flush();os.fsync(f.fileno())
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
        return digest(path)
    try:
        contract,fit=fit_only(b['fit_stage'],b['fit_source']);ph,rows=bind_rows(b['plan'],contract,fit)
        need([len(r['ids']) for r in rows]==[253,249],'fixed fit rows')
        del contract,fit
        phase='load'
        bridge=b['bridge'];state=read_bridge(bridge['path'],sha256=bridge['sha256'],plan_sha256=bridge['plan_sha256'],arm=bridge['arm'])
        m,decode,guard=load_packed(b['assets'],authenticate=live,lease_check=lambda:l.lease_live(IDENT),reserved_limit_mib=15000,deadline_monotonic=deadline)
        br=freeze_bridge(state,device=m.emb.device);del state
        frozen=(storage(m),storage(br))
        def row_inputs(row):
            t=torch.tensor(row['ids'],device=m.emb.device,dtype=torch.long)
            with torch.no_grad():x=decode(m.emb[t].contiguous(),m.emb_kind).reshape(1,len(t),2048)
            return t,x
        phase='layer0_precision'
        # The cache issue is independent of full-prefix training. Measure and preserve
        # the negative result rather than asserting away subsequent evidence.
        try:
            with torch.no_grad():
                t,x=row_inputs(rows[0]);block=m.blocks[0]
                def attention_trace(x,dtype,split):
                    x=x.to(dtype);n=x.shape[1];y=block.n1(x)
                    def project(name,z):
                        weight=getattr(block,name).weight.to(dtype)
                        if split:return torch.cat((F.linear(z[:,:-1],weight),F.linear(z[:,-1:],weight)),1)
                        return F.linear(z,weight)
                    q=block.qn(project('q',y).reshape(1,n,32,128).transpose(1,2))
                    k=block.kn(project('k',y).reshape(1,n,4,128).transpose(1,2))
                    v=project('v',y).reshape(1,n,4,128).transpose(1,2)
                    inv=1./(11158840.0**(torch.arange(0,128,2,device=x.device,dtype=torch.float32)/128))
                    p=torch.arange(n,device=x.device,dtype=torch.float32)[:,None]*inv;emb=torch.cat((p,p),-1)
                    c=emb.cos().to(dtype);s=emb.sin().to(dtype)
                    def rot(z):
                        u,w=z.chunk(2,-1);return z*c+torch.cat((-w,u),-1)*s
                    q=rot(q);k=rot(k)
                    kk=k.repeat_interleave(8,dim=1);vv=v.repeat_interleave(8,dim=1)
                    if split:
                        scores=q[:,:,-1:]@kk.transpose(-2,-1)*128**-.5
                        z=(scores.softmax(-1,dtype=torch.float32).to(dtype)@vv).transpose(1,2).contiguous().reshape(1,1,-1)
                        o=F.linear(z,block.o.weight.to(dtype))
                        residual=x[:,-1:]+o
                    else:
                        allscores=q@kk.transpose(-2,-1)*128**-.5
                        allscores=allscores.masked_fill(torch.ones(n,n,device=x.device,dtype=torch.bool).triu(1),float('-inf'))
                        allz=(allscores.softmax(-1,dtype=torch.float32).to(dtype)@vv).transpose(1,2).contiguous().reshape(1,n,-1)
                        allo=F.linear(allz,block.o.weight.to(dtype))
                        scores=allscores[:,:,-1:];z=allz[:,-1:];o=allo[:,-1:];residual=x[:,-1:]+o
                    return dict(q=q[:,:,-1:],k=k,v=v,scores=scores,attention=z,output=o,residual=residual,n2=block.n2(residual))
                for dtype,name in [(torch.float16,'fp16'),(torch.float32,'fp32')]:
                    guard();full=attention_trace(x,dtype,False);split=attention_trace(x,dtype,True);guard()
                    result={k:metric(full[k],split[k]) for k in full}
                    durable_json(out/('layer0-'+name+'.json'),dict(status='MEASURED',dtype=name,metrics=result,row_sha256=rows[0]['token_record_sha256']))
                    del full,split
                del x,t
            done['layer0_precision']='MEASURED'
        except (ValueError,RuntimeError) as e:
            durable_json(out/'layer0-error.json',dict(error_type=type(e).__name__,reason=str(e)))
            done['layer0_precision']='FAILED_RETAINED'
            if isinstance(e,torch.cuda.OutOfMemoryError):raise
            guard()
        # Same frozen physical model, bridge, seed, rank, rows and optimizer for both
        # arms; this isolates recurrence from incremental KV. Last target only.
        phase='full_prefix_microtraining'
        for name in ('PAR_ROUTER','LOOP_ROUTER'):
            sub=out/name;sub.mkdir(mode=0o700)
            durable_json(sub/'attempt.json',dict(status='RESERVED_NO_REPLAY',seed=b['plan']['seed'],rank=4,steps=2,lr=.001,optimizer='AdamW',last_target_only=True))
            w=opt=chosen=t=x=y=logits=loss=None
            try:
                torch.cuda.empty_cache();guard()
                def make():
                    w=LoopWindow((3,3),'router',rank=4,seed=b['plan']['seed']).to(m.emb.device)
                    return w,torch.optim.AdamW(w.parameters(),lr=.001,weight_decay=0.)
                w,opt=make();chosen=ParallelWitnessBridge(br) if name=='PAR_ROUTER' else br
                for step,row in enumerate(rows,1):
                    need(live(),'lease or deadline lost');guard()
                    t,x=row_inputs(row);opt.zero_grad(set_to_none=True)
                    y=w(m,x,bridge=chosen,repeat=True,specialize=True,checkpoint_grad=True)
                    logits=m.logits(y[:,-2:-1]).reshape(1,-1)
                    loss=F.cross_entropy(logits,t[-1:]);need(bool(torch.isfinite(loss)),'nonfinite loss')
                    guard();loss.backward();guard()
                    grads={k:float(p.grad.float().norm()) for k,p in w.named_parameters() if p.grad is not None}
                    need(grads and all(__import__('math').isfinite(v) for v in grads.values()) and grads.get('adapters.3.router.B',0)>0,'finite effective gradient')
                    durable_json(sub/f'{step:02d}.preupdate.json',dict(step=step,direction=row['direction'],row_sha256=row['token_record_sha256'],loss=float(loss.detach()),gradients=grads,resource=guard.overall()))
                    opt.step();updates+=1
                    need(all(bool(torch.isfinite(p).all()) for p in w.parameters()),'nonfinite update')
                    need(frozen==(storage(m),storage(br)),'frozen storage mutation')
                    cp=sub/f'{step:02d}.pt';cp_sha=save_checkpoint(cp,w,opt,step)
                    durable_json(sub/f'{step:02d}.result.json',dict(step=step,checkpoint_sha256=cp_sha,optimizer_updates=1,resource=guard.overall()))
                    del t,x,y,logits,loss;t=x=y=logits=loss=None
                    if step==1:
                        # Actual checkpoint reload before next step; not claimed equivalent
                        # to an uninterrupted real training run.
                        w,opt=make();checkpoint=torch.load(cp,map_location='cpu',weights_only=True)
                        need(checkpoint['step']==1 and digest(cp)==cp_sha,'checkpoint identity')
                        w.load_state_dict(checkpoint['model'],strict=True);opt.load_state_dict(checkpoint['optimizer'])
                        torch.set_rng_state(checkpoint['cpu_rng']);torch.cuda.set_rng_state(checkpoint['cuda_rng']);del checkpoint
                        durable_json(sub/'resume.json',dict(status='CHECKPOINT_RELOADED',checkpoint_sha256=cp_sha,step=1))
                durable_json(sub/'terminal.json',dict(status='MICROTRAINING_COMPLETE',optimizer_updates=2,checkpoint_reload=True,translation_quality='NOT_EVALUATED'))
                done[name]='MICROTRAINING_COMPLETE'
            except (ValueError,RuntimeError) as e:
                durable_json(sub/'terminal.json',dict(status='FAILED_RETAINED_NO_REPLAY',error_type=type(e).__name__,reason=str(e),updates_cumulative=updates))
                done[name]='FAILED_RETAINED'
                if isinstance(e,torch.cuda.OutOfMemoryError):raise
                # Independent arm may continue only after lease, memory and frozen base checks.
                del w,opt,chosen,t,x,y,logits,loss;w=opt=chosen=t=x=y=logits=loss=None
                torch.cuda.empty_cache();guard();need(frozen==(storage(m),storage(br)),'frozen storage mutation')
            finally:
                del w,opt,chosen,t,x,y,logits,loss
                torch.cuda.empty_cache()
        durable_json(out/'result.json',dict(status='SCOPED_RESEARCH_TERMINAL',segments=done,optimizer_updates=updates,free_generation_requests=0,formal_el03_pass=False,formal_el04_pass=False,translation_quality='NOT_EVALUATED',resource=guard.overall()))
        durable_json(out/'terminal.json',dict(status='SCOPED_RESEARCH_TERMINAL',result_sha256=digest(out/'result.json'),release_verified=False))
        return 0
    except Exception as exc:
        durable_json(out/'terminal.json',dict(status='HOLD_NO_REPLAY',phase=phase,error_type=type(exc).__name__,reason=str(exc),segments=done,optimizer_updates=updates,release_verified=False))
        raise
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['controller','worker','check']);p.add_argument('--sha256',required=True);x=p.parse_args()
    os.umask(0o077)
    if x.mode=='check':
        b,h=local_contract(x.sha256);need(not os.path.lexists(OUT),'prior output');no_unit_or_worker(IDENT,OUT/'worker');print('LOCAL_CONTRACT_PASS',h);return
    sys.exit(controller(x.sha256) if x.mode=='controller' else worker(x.sha256))
if __name__=='__main__':main()
