"""Gateway-started, local-only, bounded segmented research. No GitHub runtime access."""
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path('/home/cc/.cache/mt-pruning')
OLD=ROOT/'r38-r3-el03-executable-v7-deadline'
OLD_TICKET=ROOT/'r38-r3-el03-v7-7654926551-once-ticket.json'
OLD_SHA='912380e28513ac29629019e073e335d362511d3608cf8d8eea55bf751e808e44'
BATCH='r38-r4-m02-memory-v1-01'
HOLDER='r38-r3-el03-local-controller'
OUT=ROOT/BATCH
UNIT='el03-r38-r4-w1-memory-v1'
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
    pin_file(Path(__file__).with_name('memory.py'),'e718c14593558dfb145689f4846043111401ffd270263642e572f09f949f3b0a')
    pin_file(ROOT/'r38-r4-local-handoff-v1/receipt.json','ae18f0040bab43e016c29b7ea50cfbd2af651f1c93d5e7e2dc47fa1cd8c21580')
    pin_file(Path(__file__).with_name('hierarchical_memory.py'),'f094fd3a0e4dd7039cc835f98f28dce080e815bef55d36c89f0f98560a7b97d4')
    pin_file(Path(__file__).with_name('hierarchical_coverage.py'),'7e8fb705ccca55b346e6453b4ab9f22e6b2ddc6618f18b7ede37e37da510cea6')
    pin_file(Path(__file__).with_name('quality.py'),'11c367441c370f53ca7f58da64887bab66a04b048fdf3331fcc0b6364fb27939')
    pin_file(Path(__file__).with_name('core_panel.py'),'95782329eb4d6387fbde9773b8a18d69e93f1e5108605b1555bb5c9b952cdbbd')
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
    durable_json(OUT/'attempt.json',dict(status='RESERVED_NO_REPLAY',batch=BATCH,script_sha256=script_sha,bundle_sha256=bh,scope='R4 M02 four-arm hierarchical memory pilot, 36 updates, eight generation requests',resource=resource,execution='gateway_local_only'))
    rc=None
    try:
        need(time.monotonic()<deadline,'admission expired before wrapper')
        cmd=[str(l.LEASE),'run','--holder',HOLDER,'--project','mt-pruning-platform','--batch',BATCH,'--kind','gpu','--max-minutes','120','--unit',BATCH,'--hold-akg-lock','--','/usr/bin/timeout','--signal=TERM','--kill-after=10s','6600s',str(l.WORKER_PYTHON),'-B',str(Path(__file__).resolve()),'worker','--sha256',script_sha]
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
    b,bh=local_contract(script_sha);need(l.lease_live(IDENT),'live shared lease');l.check_gpu_capacity()
    import torch,math
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from technical_worker import fit_only,validate_bundle
    from packed_entry import load_packed
    from el03_zero_update import storage
    from fit_witness_input import sha
    from memory import Memory,addresses,accounting,ADDRESS_ID,SIZES,OFFSETS,HASH_PERSON
    import struct
    from hierarchical_memory import HierarchicalMemory,indexed,ORDERS
    from hierarchical_coverage import fit_index
    from core_panel import select,meta
    from tokenizers import Tokenizer
    need(validate_bundle(b)==bh,'local bundle')
    deadline=time.monotonic()+6570
    def live():return l.lease_live(IDENT) and time.monotonic()<deadline
    out=OUT/'worker';out.mkdir(mode=0o700,exist_ok=False)
    durable_json(out/'attempt.json',dict(scope='R4_M02_CORE_LIMITED_SCREEN',optimizer_cap=36,free_generation_requests=8,poi_rows=0,address_id=ADDRESS_ID,accounting=accounting()))
    phase='fit';updates=0
    try:
        contract,fit=fit_only(b['fit_stage'],b['fit_source'])
        train,probe,gen,counts=select(ROOT,b,contract,fit)
        tokenizer=contract['baseline']['models']['tokenizer']
        tok=Tokenizer.from_file(str(pin_file(Path(tokenizer['host_path'])/'tokenizer.json',tokenizer['tokenizer_json_sha256'])))
        eos=tokenizer['eos_token'];need(eos==120025,'EOS')
        slots,_=fit_index(train,ORDERS,b['plan']['seed'])
        durable_json(out/'panel.json',dict(train=[meta(r) for r in train],probe=[meta(r) for r in probe],generation=[meta(r) for r in gen],available=counts,scope='CORE_LIMITED_NEW_FIT_ONLY_NOT_INDEPENDENT_QUALITY',generation_caps=[min(192,max(64,len(r['ids'])-r['start']+48)) for r in gen],gate='screen only; no candidate promotion without additional paired generation and source-grounded review'))
        # Index derived from the train rows only; no probe/eval data.
        durable_json(out/'hierarchical-index.json',dict(orders=ORDERS,slots=[{str(k):v for k,v in x.items()} for x in slots],minimum_support=[1,1,2,2]))
        del contract,fit
        phase='model'
        m,decode,guard=load_packed(b['assets'],authenticate=live,lease_check=lambda:l.lease_live(IDENT),reserved_limit_mib=15000,deadline_monotonic=deadline)
        frozen=storage(m)
        def make():
            model=(HierarchicalMemory if arm=='HIERARCHICAL' else Memory)(seed=b['plan']['seed']).to(m.emb.device)
            return model,torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0.)
        def address_for(ids):
            if arm=='NGRAM':return addresses(ids,[0]*len(ids),seed=b['plan']['seed'])[0]
            # Same per-head capacity/parameters/projection and hash; only the observed current token is used.
            return [[o+int.from_bytes(hashlib.blake2b(struct.pack('<I',t),key=struct.pack('<II',b['plan']['seed'],j),digest_size=8,person=HASH_PERSON).digest(),'little')%n for j,(o,n) in enumerate(zip(OFFSETS,SIZES))] for t in ids]
        def hidden_for(ids,mode,training):
            guard();t=torch.tensor(ids,device=m.emb.device,dtype=torch.long)
            with torch.no_grad():x=decode(m.emb[t].contiguous(),m.emb_kind).reshape(1,len(t),2048)
            if arm=='HIERARCHICAL':
                raw,valid=indexed(ids,slots,b['plan']['seed'])
                idx=torch.tensor(raw,device=m.emb.device,dtype=torch.long).unsqueeze(0);mask=torch.tensor(valid,device=m.emb.device,dtype=torch.bool).unsqueeze(0)
            else:idx=torch.tensor(address_for(ids),device=m.emb.device,dtype=torch.long).unsqueeze(0)
            for i,block in enumerate(m.blocks):
                if training and i>3:x=checkpoint(block,x,use_reentrant=False)
                else:x=block(x)
                if i==3 and mode!='off':
                    if arm=='HIERARCHICAL':x=memory(x.float(),idx,mask,mode=mode).to(x.dtype)
                    else:x=memory(x.float(),idx,mode=mode).to(x.dtype)
            return m.norm(x),t
        def response(row,mode,training):
            y,t=hidden_for(row['ids'],mode,training)
            hidden=y[:,row['start']-1:-1];targets=t[row['start']:]
            need(hidden.shape[1]==targets.numel()>0,'response alignment')
            def ce(h,target):return F.cross_entropy(m.logits(h).reshape(-1,m.emb.shape[0]),target,reduction='sum')
            parts=[];correct=0;n=targets.numel()
            for a in range(0,n,8):
                h=hidden[:,a:a+8];target=targets[a:a+8]
                if training:parts.append(checkpoint(ce,h,target,use_reentrant=False))
                else:
                    logits=m.logits(h).reshape(-1,m.emb.shape[0]);parts.append(F.cross_entropy(logits,target,reduction='sum'));correct+=int((logits.argmax(-1)==target).sum())
            loss=torch.stack(parts).sum()/n;need(bool(torch.isfinite(loss)),'finite loss');guard();return loss,n,correct
        def assess(mode,path):
            rr=[]
            with torch.no_grad():
                for row in probe:
                    loss,n,c=response(row,mode,False);rr.append(dict(**meta(row),nll=float(loss),correct=c))
            n=sum(r['response_tokens'] for r in rr)
            r=dict(rows=rr,nll=sum(r['response_tokens']*r['nll'] for r in rr)/n,token_accuracy=sum(r['correct'] for r in rr)/n,mode=mode)
            durable_json(path,r);return r
        requests=0
        def generate(arm,sub,mode):
            nonlocal requests
            rows=[]
            for i,row in enumerate(gen):
                ids=list(row['ids'][:row['start']]);new=[];cap=min(192,max(64,len(row['ids'])-row['start']+48));started=time.monotonic()
                durable_json(sub/f'gen-{i:02d}.attempt.json',dict(**meta(row),cap=cap))
                requests+=1
                with torch.no_grad():
                    for _ in range(cap):
                        need(live(),'lease/deadline');y,_=hidden_for(ids,mode,False)
                        logits=m.logits(y[:,-1:]);need(bool(torch.isfinite(logits).all()),'finite logits')
                        token=int(logits.argmax(-1).item());ids.append(token);new.append(token);guard()
                        if token==eos:break
                rowout=dict(hypothesis=tok.decode(new,skip_special_tokens=True),reference=tok.decode(row['ids'][row['start']:],skip_special_tokens=True),eos=new[-1]==eos,capped=len(new)==cap and new[-1]!=eos)
                durable_json(sub/f'gen-{i:02d}.local-text.json',rowout)
                rows.append((rowout,dict(**meta(row),generated_tokens=len(new),seconds=time.monotonic()-started,hypothesis_sha256=sha(rowout['hypothesis'].encode()),reference_sha256=sha(rowout['reference'].encode()))))
            py=ROOT/'r37-d04-matched-eval-v1/venv/bin/python'
            scored=json.loads(subprocess.check_output([str(py),'-B',str(Path(__file__).with_name('quality.py'))],input=json.dumps([x[0] for x in rows]),text=True,timeout=60,env=dict(os.environ,CUDA_VISIBLE_DEVICES='')))
            outrows=[dict(**m,**score) for (_,m),score in zip(rows,scored['rows'])]
            for i,r in enumerate(outrows):durable_json(sub/f'gen-{i:02d}.result.json',r)
            return dict(metric=scored['metric'],sacrebleu=scored['sacrebleu'],rows=outrows)
        metrics={};completed={};generation={}
        arm='BASE';sub=out/arm;sub.mkdir(mode=0o700)
        memory,opt=make()
        try:
            base=assess('off',sub/'off.json');generation[arm]=generate(arm,sub,'off')
            completed[arm]='COMPLETE';durable_json(sub/'terminal.json',dict(status='COMPLETE',optimizer_updates=0,generation=generation[arm]))
        finally:
            del memory,opt;torch.cuda.empty_cache()
        for arm in ('UNIGRAM','NGRAM','HIERARCHICAL'):
            sub=out/arm;sub.mkdir(mode=0o700)
            memory,opt=make();arm_updates=0
            durable_json(sub/'attempt.json',dict(arm=arm,steps=12,seed=b['plan']['seed'],lr=.001,parameters=accounting()['parameters'],checkpoint_every=4))
            try:
                phase=arm+'_baseline';off=assess('off',sub/'off-before.json');pre=assess('on',sub/'on-before.json')
                need(all(abs(a['nll']-z['nll'])<=1e-7 and a['correct']==z['correct'] for a,z in zip(off['rows'],pre['rows'])),'zero-memory baseline')
                phase=arm+'_train'
                for step,row in enumerate(train,1):
                    need(live(),'lease/deadline')
                    opt.zero_grad(set_to_none=True);loss,n,_=response(row,'on',True);loss.backward();guard()
                    grads={k:float(p.grad.float().norm()) for k,p in memory.named_parameters() if p.grad is not None}
                    need(grads.get('table',0)>0 and all(math.isfinite(v) for v in grads.values()),'effective finite memory gradient')
                    durable_json(sub/f'{step:02d}.preupdate.json',dict(step=step,**meta(row),nll=float(loss.detach()),gradients=grads,resource=guard.overall()))
                    opt.step();updates+=1;arm_updates+=1
                    need(storage(m)==frozen and all(bool(torch.isfinite(p).all()) for p in memory.parameters()),'frozen or nonfinite')
                    rec=dict(step=step,resource=guard.overall())
                    if step%4==0:
                        cp=sub/f'{step:02d}.pt'
                        with cp.open('xb') as f:
                            torch.save(dict(step=step,model=memory.state_dict(),optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),f);f.flush();os.fsync(f.fileno())
                        rec['checkpoint_sha256']=digest(cp)
                    durable_json(sub/f'{step:02d}.result.json',rec);del loss
                    if step==8:
                        memory,opt=make();ck=torch.load(cp,map_location='cpu',weights_only=True)
                        need(ck['step']==step and digest(cp)==rec['checkpoint_sha256'],'checkpoint reload identity')
                        memory.load_state_dict(ck['model'],strict=True);opt.load_state_dict(ck['optimizer'])
                        torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['cuda_rng']);del ck
                        durable_json(sub/'resume.json',dict(step=step,checkpoint_sha256=rec['checkpoint_sha256']))
                phase=arm+'_probe'
                post=assess('on',sub/'on-after.json');shuffled=assess('shuffled',sub/'shuffled-after.json');off_after=assess('off',sub/'off-after.json')
                need(all(abs(a['nll']-z['nll'])<=1e-7 and a['correct']==z['correct'] for a,z in zip(off['rows'],off_after['rows'])),'frozen reference drift')
                metrics[arm]={k:dict(nll=v['nll'],token_accuracy=v['token_accuracy']) for k,v in [('off',off),('pre',pre),('post',post),('shuffled',shuffled)]}
                generation[arm]=generate(arm,sub,'on')
                completed[arm]='COMPLETE';durable_json(sub/'terminal.json',dict(status='COMPLETE',optimizer_updates=arm_updates,metrics=metrics[arm],generation=generation[arm]))
            except (ValueError,RuntimeError) as e:
                completed[arm]='FAILED_RETAINED';durable_json(sub/'terminal.json',dict(status='FAILED_RETAINED',optimizer_updates=arm_updates,reason=str(e),error_type=type(e).__name__))
                if isinstance(e,torch.cuda.OutOfMemoryError):raise
                need(live() and storage(m)==frozen,'unsafe continuation');guard()
            finally:
                del memory,opt;torch.cuda.empty_cache()
        result=dict(status='CORE_LIMITED_MATCHED_RESEARCH_TERMINAL',segments=completed,optimizer_updates=updates,free_generation_requests=requests,poi_rows=0,metrics=metrics,generation=generation,resource=guard.overall(),formal_ng03_pass=False,translation_quality='SMALL_FIT_ONLY_GENERATION_SCREEN_SEMANTIC_REVIEW_PENDING',matched_trainable_control='UNIGRAM_AND_ORIGINAL_NGRAM',formal_m02_pass=False)
        durable_json(out/'result.json',result);durable_json(out/'terminal.json',dict(status='SCOPED_RESEARCH_TERMINAL',result_sha256=digest(out/'result.json'),release_verified=False));return 0
    except Exception as exc:
        durable_json(out/'terminal.json',dict(status='HOLD_NO_REPLAY',phase=phase,error_type=type(exc).__name__,reason=str(exc),optimizer_updates=updates,release_verified=False));raise
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['controller','worker','check']);p.add_argument('--sha256',required=True);x=p.parse_args()
    os.umask(0o077)
    if x.mode=='check':
        b,h=local_contract(x.sha256);need(not os.path.lexists(OUT),'prior output');no_unit_or_worker(IDENT,OUT/'worker');print('LOCAL_CONTRACT_PASS',h);return
    sys.exit(controller(x.sha256) if x.mode=='controller' else worker(x.sha256))
if __name__=='__main__':main()
