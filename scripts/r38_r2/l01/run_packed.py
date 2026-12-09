"""Lease-bound actual packed training and greedy research evaluation.
No native adoption; persistent attempt accounting; incomplete attempts fail closed.
"""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from prepare_inputs import prepare,metric_call,PLAN,ROLE,sha,canon
from matched_loop import WindowAdapter,window_forward
RUNTIME_PINS={'i61_gguf_model.py':'a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35','i60_gguf_linear.py':'f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6'}
def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()
def durable_json(p,d):
    # Exclusive create, no overwrite of an attempt or receipt.
    with p.open('x') as f:
        json.dump(d,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    sync_dir(p.parent)
def sync_dir(p):
    fd=os.open(p,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def durable_checkpoint(p,d):
    tmp=p.with_suffix('.partial')
    with tmp.open('xb') as f:torch.save(d,f);f.flush();os.fsync(f.fileno())
    assert not p.exists()
    os.rename(tmp,p);sync_dir(p.parent)
def read(p):return json.loads(p.read_text())
def validate_lease(batch):
    root=Path.home()/'.cache/mt-pruning'
    path=root.parent/'v100-shared-lease/lease.json'
    raw=path.read_text()
    try:lease=json.loads(raw)
    except json.JSONDecodeError:
        bad='"mt_units":'+chr(34)*4
        assert raw.count(bad)==1
        lease=json.loads(raw.replace(bad,'"mt_units":'+chr(34)*2))
    assert lease['project']=='mt-pruning-platform' and lease['kind']=='gpu' and lease['batch']==batch
    assert '/'+lease['unit']+'.service' in Path('/proc/self/cgroup').read_text()
    assert set(lease['locks_held'])=={'shared','mt-pipeline','mt-batch','akg-manual-full'}
    for lock in (root.parent/'v100-shared-lease/lease.lock',root/'r23-admissions/pipeline.lock',root/'r23-admissions/batch.lock',Path.home()/'audio-kg-full-two-r10/manual-full.lock'):
        assert lock.is_file() and subprocess.run(['flock','-n',str(lock),'true']).returncode==1
    return lease['unit']
def model_load(c):
    root=Path.home()/'.cache/mt-pruning';runtime=root/'r32-capability-recovery-v2'
    for n,h in RUNTIME_PINS.items():assert hash_file(runtime/n)==h
    model=Path(c['baseline']['models']['student']['host_path'])
    assert model.stat().st_size==c['baseline']['models']['student']['bytes']
    assert hash_file(model)==c['baseline']['models']['student']['sha256']
    assert torch.cuda.get_device_capability()==(7,0)
    torch.set_num_threads(4)
    sys.path[:0]=[str(runtime),str(root/'r28-flex/llama.cpp/gguf-py')]
    import gguf
    from i61_gguf_model import Store,Model
    from i60_gguf_linear import decode
    store=Store(gguf.GGUFReader(model).tensors)
    m=Model(store,adapt=False).eval()
    assert len(store.used)==766 and store.bytes==11288874752 and not list(m.parameters())
    return m,decode,model
def embed(m,decode,ids):
    x=torch.tensor([ids],device='cuda',dtype=torch.long)
    return x,decode(m.emb[x.reshape(-1)].contiguous(),m.emb_kind).reshape(1,len(ids),2048)
def mem():
    torch.cuda.synchronize()
    d={'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20}
    assert d['peak_reserved_mib']<=15000
    return d
def contiguous_receipts(out,arm):
    done=[]
    for i in range(1,arm['updates']+1):
        a=out/f'{i:02}.attempt.json';r=out/f'{i:02}.result.json';ck=out/f'{i:02}.pt'
        if not a.exists():
            assert not r.exists() and not ck.exists() and not ck.with_suffix('.partial').exists()
            # no future attempt after a missing step
            assert not any((out/f'{j:02}.attempt.json').exists() for j in range(i+1,arm['updates']+1))
            break
        assert r.is_file() and ck.is_file(),f'incomplete consumed attempt {i}: HOLD, no automatic replay'
        x=read(r);assert x['update']==i and x['arm']==arm['id'] and x['plan_sha256']==PLAN and hash_file(ck)==x['checkpoint_sha256']
        done.append(x)
    return done
def run_train(args):
    assert args.updates in (1,2) # bounded segment; first two are preflight, not extra steps.
    lease=validate_lease(args.batch)
    p,c,fit,*_=prepare(args.stage,include_eval=False)
    arm=next(x for x in p['arms'] if x['id']==args.arm)
    assert arm['updates']==22
    out=args.stage/'runs'/arm['id'];out.mkdir(parents=True,exist_ok=True,mode=0o700)
    done=contiguous_receipts(out,arm)
    start=len(done);end=start+args.updates
    assert end<=arm['updates'] and (start!=0 or args.updates==2)
    if start>=2:
        # Do not promote preflight to training continuation until all five preflights
        # have completed; separate controller-reviewed resource/cost/eval gate required.
        gate=read(args.stage/'continuation-authority.json')
        assert gate['plan_sha256']==PLAN and gate['status']=='CONTROLLER_ACCEPTED_ACTUAL_PREFLIGHT_ALL_ARMS'
        assert gate['code_sha256']==hash_file(Path(__file__))
        assert set(gate['preflight_receipts'])=={x['id'] for x in p['arms'] if x['updates']}
        for k,v in gate['preflight_receipts'].items():assert hash_file(args.stage/'runs'/k/'02.result.json')==v
    m,decode,path=model_load(c);frozen={n:(x,x._version) for n,x in m.named_buffers()}
    torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    adapter=WindowAdapter().cuda();assert sum(x.numel() for x in adapter.parameters())==arm['params']
    opt=torch.optim.AdamW(adapter.parameters(),lr=p['optimizer']['lr'],weight_decay=0)
    if start:
        state=torch.load(out/f'{start:02}.pt',map_location='cpu',weights_only=True)
        assert state['plan_sha256']==PLAN and state['arm']==arm['id'] and state['update']==start
        adapter.load_state_dict(state['adapter']);opt.load_state_dict(state['optimizer'])
    torch.cuda.reset_peak_memory_stats()
    identity=[]
    if start==0:
        # First scheduled sample per direction, no additional optimizer update.
        for d in ('my-zh','zh-my'):
            row=next(fit[x['group']] for x in p['fit_schedule'][0]['groups'] if x['direction']==d)
            with torch.no_grad():
                x,h=embed(m,decode,row['ids']);ref=m.hidden(x,grad=False)
                on={};off={}
                a=window_forward(m,h,adapter,arm,observe=on)
                b=window_forward(m,h,adapter,arm,enabled=False,observe=off)
                assert torch.equal(ref,a) and torch.equal(ref,b) and on['candidate_delta_norm']>0
                st=row['start'];z=m.logits(ref[:,st-1:-1]);w=m.logits(a[:,st-1:-1])
                assert torch.equal(z,w) and torch.isfinite(z).all()
                assert len(on['block_calls'])==48+arm['extra_physical_block_visits'] and len(off['block_calls'])==48
                identity.append(dict(direction=d,hidden_and_logits_bit_identity=True,extra_visits=arm['extra_physical_block_visits'],candidate_delta_norm=on['candidate_delta_norm'],memory=mem()))
                del x,h,ref,a,b,z,w
        durable_json(out/'identity.json',dict(plan_sha256=PLAN,arm=arm['id'],rows=identity,lease=lease))
    for i in range(start+1,end+1):
        schedule=p['fit_schedule'][i-1];assert schedule['update']==i
        # Record attempt before any optimizer update. Crash is consumed; never silently retry.
        durable_json(out/f'{i:02}.attempt.json',dict(arm=arm['id'],update=i,plan_sha256=PLAN,schedule_sha256=sha(canon(schedule)),lease=lease))
        t=time.monotonic();opt.zero_grad(set_to_none=True)
        losses=[];count=0
        for entry in schedule['groups']:
            row=fit[entry['group']];x,h=embed(m,decode,row['ids'])
            obs={};y=window_forward(m,h,adapter,arm,grad=True,observe=obs)
            st=row['start'];z=m.logits(y[:,st-1:-1]).reshape(-1,120832)
            target=x[0,st:];loss=F.cross_entropy(z,target)
            assert torch.isfinite(loss) and len(obs['block_calls'])==48+arm['extra_physical_block_visits']
            (loss/len(schedule['groups'])).backward()
            losses.append(dict(direction=row['direction'],loss=float(loss.detach()),tokens=len(row['ids']),response_tokens=len(target)))
            count+=obs['routed_expert_calls_per_token']*len(row['ids'])
            del x,h,y,z,target,loss
            mem()
        grads={n:float(x.grad.float().norm()) for n,x in adapter.named_parameters()}
        assert all(torch.isfinite(x.grad).all() for x in adapter.parameters()) and grads['g']+grads['b']>0
        if i==1:assert grads['A']==grads['B']==0
        else:assert grads['A']>0 and grads['B']>0
        torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.0,error_if_nonfinite=True);opt.step()
        assert all(x._version==ver and x.grad is None for x,ver in frozen.values())
        assert all(torch.isfinite(x).all() for x in adapter.parameters())
        memory=mem()
        ck=out/f'{i:02}.pt'
        durable_checkpoint(ck,dict(plan_sha256=PLAN,arm=arm['id'],update=i,adapter=adapter.state_dict(),optimizer=opt.state_dict()))
        receipt=dict(arm=arm['id'],update=i,plan_sha256=PLAN,lease=lease,groups=10,tokens=schedule['tokens'],losses=losses,grads=grads,checkpoint_sha256=hash_file(ck),memory=memory,forward_routed_expert_calls=count,wall_seconds=time.monotonic()-t)
        durable_json(out/f'{i:02}.result.json',receipt)
        print(json.dumps(receipt,sort_keys=True),flush=True)
    assert hash_file(path)==p['base_sha256']
def greedy(m,decode,adapter,arm,ids,n_predict,eos):
    # No fictitious cache equivalence. Full-prefix recomputation is deliberately
    # reference-only, and may be impractical; measure time and stop on lease failure.
    out=[];calls=0
    with torch.no_grad():
        for _ in range(n_predict):
            x,h=embed(m,decode,ids+out)
            obs={};y=window_forward(m,h,adapter,arm,observe=obs)
            z=m.logits(y[:,-1:]);assert torch.isfinite(z).all()
            tok=int(z.argmax(-1).item());calls+=obs['routed_expert_calls_per_token']*len(x[0])
            del x,h,y,z
            if tok==eos:return out,'EOS',calls
            out.append(tok)
            mem()
    return out,'LENGTH',calls
def run_eval(args):
    lease=validate_lease(args.batch)
    p,c,_,ev,tok,spec,_=prepare(args.stage)
    arm=next(x for x in p['arms'] if x['id']==args.arm)
    # All arms must complete exact training before any evaluation request.
    for a in p['arms']:
        if a['updates']:assert len(contiguous_receipts(args.stage/'runs'/a['id'],a))==a['updates']
    q=ev[args.group];assert q['role'] in ('calibration','selection')
    out=args.stage/'eval'/arm['id'];out.mkdir(parents=True,exist_ok=True,mode=0o700)
    k=sha(args.group.encode());a=out/(k+'.attempt.json');result=out/(k+'.result.json')
    assert not a.exists() and not result.exists()
    assert sum(1 for _ in (args.stage/'eval').glob('*/*.attempt.json'))<p['max_new_generation_requests']
    m,decode,path=model_load(c);adapter=None
    if arm['updates']:
        adapter=WindowAdapter().cuda()
        state=torch.load(args.stage/'runs'/arm['id']/'22.pt',map_location='cpu',weights_only=True)
        assert state['plan_sha256']==PLAN and state['arm']==arm['id'] and state['update']==22
        adapter.load_state_dict(state['adapter'])
    durable_json(a,dict(arm=arm['id'],group=args.group,request_sha256=q['request_sha256'],role=q['role'],plan_sha256=PLAN,lease=lease))
    t=time.monotonic();tokens,stop,calls=greedy(m,decode,adapter,arm,q['ids'],spec['n_predict'],120025)
    hyp=tok.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    score=metric_call(hyp,q['reference'])['chrf2pp']
    # Raw predictions remain only in private source-host result, never GitHub or stdout.
    record=dict(arm=arm['id'],group=args.group,direction=q['direction'],role=q['role'],request_sha256=q['request_sha256'],prediction=hyp,prediction_tokens=tokens,prediction_sha256=sha(hyp.encode()),stop=stop,chrf2pp=score,wall_seconds=time.monotonic()-t,forward_routed_expert_calls=calls,memory=mem(),semantic_guards='PENDING_INDEPENDENT_REFERENCE_REVIEW',packed_only=True)
    assert hash_file(path)==p['base_sha256']
    durable_json(result,record)
    print(json.dumps({k:v for k,v in record.items() if k not in ('prediction','prediction_tokens')},sort_keys=True),flush=True)
def main():
    a=argparse.ArgumentParser();a.add_argument('kind',choices=['train','eval']);a.add_argument('--stage',type=Path,required=True);a.add_argument('--batch',required=True);a.add_argument('--arm',required=True);a.add_argument('--updates',type=int,default=2);a.add_argument('--group')
    x=a.parse_args();os.umask(0o077)
    (run_train if x.kind=='train' else run_eval)(x)
if __name__=='__main__':main()
