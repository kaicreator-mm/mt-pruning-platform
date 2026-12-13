"""Four-arm bounded experiment core; caller supplies admitted rows, model and guard.
Does not load data, acquire leases, or confer runtime/data authority.
"""
import hashlib,json,os
from pathlib import Path
import torch
from train_step import step
from response_ce import response_ce

ARMS=('BASE','BARE_REPEAT','NONREPEAT_ADAPTER','REPEAT_ADAPTER')
TRAINABLE=ARMS[2:]

def write(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())

def digest_ids(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def run(out,rows,adapters,hidden,logits,score,*,guard,frozen_identity,expected_frozen,eos,device='cpu',lr=.001,cap=192):
    """12 steps per arm, 4 probes, 2 generations per arm. No automatic replay.
    hidden(arm, adapter, ids, training) and score(row, generated_ids) are caller-owned.
    Output is a local evidence directory, not a scientific or admission verdict.
    """
    if set(rows)!={'train','probe','generation'} or [len(rows[k]) for k in ('train','probe','generation')]!=[12,4,2]:
        raise ValueError('fixed panel size')
    if type(cap) is not int or not 1<=cap<=192 or type(eos) is not int or eos<0:
        raise ValueError('generation bound')
    seen=set();groups=set()
    for role in ('train','probe','generation'):
        count={'my-zh':0,'zh-my':0}
        for r in rows[role]:
            ids=r['ids'];start=r['start'];key=r['token_record_sha256'];group=r['group']
            if not key or not group or key in seen or group in groups or type(start) is not int or not 1<=start<len(ids)<=512 or any(type(t) is not int or t<0 for t in ids):
                raise ValueError('panel identity or geometry')
            seen.add(key);groups.add(group);count[r['direction']]+=1
        if len(set(count.values()))!=1:raise ValueError('direction balance')
    if set(adapters)!=set(TRAINABLE):raise ValueError('matched adapters')
    a,b=(adapters[k] for k in TRAINABLE)
    pa,pb=dict(a.named_parameters()),dict(b.named_parameters())
    if pa.keys()!=pb.keys() or set(pa)!={'down.weight','up.weight'} or any(not torch.equal(pa[k],pb[k]) or pa[k].data_ptr()==pb[k].data_ptr() for k in pa) or torch.count_nonzero(pa['up.weight']).item():
        raise ValueError('matched zero initialization or shared storage')
    def check():
        guard()
        if frozen_identity()!=expected_frozen:raise RuntimeError('frozen identity drift')
    def ids_for(r):return torch.tensor(r['ids'],device=device,dtype=torch.long)
    def probe(arm,ad):
        result=[]
        with torch.no_grad():
            for r in rows['probe']:
                check();ids=ids_for(r);loss=response_ce(hidden(arm,ad,ids,False),ids,r['start'],logits)
                result.append({'token_record_sha256':r['token_record_sha256'],'nll':float(loss),'tokens':len(r['ids'])-r['start']})
        return result
    check();out=Path(out);out.mkdir(mode=0o700,exist_ok=False)
    totals={'update_attempts':0,'confirmed_updates':0,'generation_attempts':0,'scored_generations':0};summary={}
    write(out/'attempt.json',{'optimizer_cap':24,'generation_cap':8,'scope':'CALLER_BOUND_DEVELOPMENT_ONLY'})
    try:
        for arm in ARMS:
            sub=out/arm;sub.mkdir(mode=0o700);ad=adapters.get(arm);before=probe(arm,ad)
            write(sub/'probe-before.json',before)
            if ad is not None:
                opt=torch.optim.AdamW(ad.parameters(),lr=lr,weight_decay=0)
                for i,r in enumerate(rows['train'],1):
                    check();totals['update_attempts']+=1
                    write(sub/f'{i:02d}.attempt.json',{'step':i,'token_record_sha256':r['token_record_sha256']})
                    rec=step(ad,opt,lambda ids:hidden(arm,ad,ids,True),logits,ids_for(r),r['start'],guard=guard,frozen_identity=frozen_identity,expected_frozen=expected_frozen)
                    totals['confirmed_updates']+=1
                    if i%4==0:
                        p=sub/f'{i:02d}.pt'
                        with p.open('xb') as f:torch.save({'step':i,'adapter':ad.state_dict(),'optimizer':opt.state_dict()},f);f.flush();os.fsync(f.fileno())
                        rec['checkpoint_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
                    write(sub/f'{i:02d}.result.json',rec)
            after=probe(arm,ad) if ad is not None else before
            write(sub/'probe-after.json',after);gen=[]
            for i,r in enumerate(rows['generation']):
                check();totals['generation_attempts']+=1;new=[];prefix=list(r['ids'][:r['start']])
                write(sub/f'gen-{i}.attempt.json',{'token_record_sha256':r['token_record_sha256'],'cap':cap})
                with torch.no_grad():
                    for _ in range(cap):
                        check();ids=torch.tensor(prefix+new,device=device,dtype=torch.long);z=logits(hidden(arm,ad,ids,False)[:,-1:])
                        if not bool(torch.isfinite(z).all()):raise RuntimeError('nonfinite generation logits')
                        new.append(int(z.argmax(-1).item()))
                        if new[-1]==eos:break
                flags={'eos':new[-1]==eos,'capped':len(new)==cap and new[-1]!=eos}
                rec=dict(score(r,new),direction=r['direction'],token_record_sha256=r['token_record_sha256'],generated_tokens=len(new),generated_ids_sha256=digest_ids(new),**flags)
                write(sub/f'gen-{i}.result.json',rec);totals['scored_generations']+=1;gen.append(rec)
            summary[arm]={'probe_before':before,'probe_after':after,'generation':gen}
            write(sub/'terminal.json',{'status':'COMPLETE'})
        check();result={'status':'DEVELOPMENT_TERMINAL','totals':totals,'arms':summary,'promotion_eligible':False}
        write(out/'terminal.json',result);return result
    except Exception as exc:
        write(out/'terminal.json',{'status':'FAILED_NO_REPLAY','totals':totals,'error_type':type(exc).__name__});raise
