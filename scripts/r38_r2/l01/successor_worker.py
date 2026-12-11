"""V4 leased worker adapter, no standalone execution or dispatch entry.

Reuse the reviewed V3 scientific path. Caller must authenticate the V4
admission and exact source closure before entering this function, using the
canonical isolated leased interpreter. No old roots are written.
"""
import time
from dataclasses import asdict
from successor_boundary import Boundary, canonical, digest, require, DEADLINE, METADATA_SHA
from successor_journal import exclusive


def paths(v3):
    return (v3.STAGE/'reference-formal-recovery-v4',
            v3.base.OPS/'reference-formal-recovery-v4')


def bind_attempt(v3, p, cid, slot, admission_sha):
    """Verify durable controller reservation before loading anything scientific."""
    out, ctrl = paths(v3)
    require(type(cid) is int and cid>0 and type(slot) is int and 67<=slot<=384, 'V4 slot')
    require(out.is_dir() and ctrl.is_dir() and not out.is_symlink() and not ctrl.is_symlink(), 'V4 roots')
    d=ctrl/f'{slot:03}'
    require(d.is_dir() and not d.is_symlink(), 'reserved slot directory')
    entry=v3.read(ctrl/'entry.json')
    require(entry==dict(admission_sha=admission_sha,request_sha=METADATA_SHA,
        inherited=asdict(Boundary()),first_index=66,first_slot=67), 'entry identity')
    jr=ctrl/f'{slot:03}.attempt.json'; raw=jr.read_bytes(); j=v3.read(jr)
    require(raw==canonical(j) and j['admission_sha']==admission_sha, 'journal identity')
    before=Boundary(**{**j['before'],'pending':None})
    require(j['before']['pending'] is None, 'pending prior')
    reserved=before.reserve(**j['plan'])
    require(canonical(asdict(reserved))==canonical(j['reserved']), 'reservation arithmetic')
    att=v3.read(d/'attempt.json'); i=att['index']; gi=att['group_index']
    require(type(i) is int and 66<=i<=192 and type(gi) is int and gi>=0, 'request/group')
    row=p['rows'][i-1]; require(row['index']==i and gi<len(row['lease_groups']), 'frozen group index')
    g=row['lease_groups'][gi]; plan=j['plan']
    require(att['slot']==slot==plan['slot'] and att['admission']==cid and att['batch']==f'r38-r2-l01-formal-recovery-v4-{slot:03}'
            and i==plan['index'] and att['outer_deadline_epoch']==DEADLINE and att['identity_sha256']==v3.sha(v3.identity(row))
            and att['prompt_tokens']==row['prompt_tokens'] and att['group']==g and att['journal_attempt_sha256']==digest(raw)
            and plan['planned_segments']==g['segments'] and plan['planned_decisions']==g['segments']*16
            and plan['current_request_decisions']==g['start_decision'], 'worker reservation binding')
    require(not any((d/n).exists() for n in ('worker-attempt.json','worker.json','seal.json','external.json'))
            and not (ctrl/f'{slot:03}.sealed.json').exists(), 'worker already attempted')
    seg=v3.Segments(out/f'{i:03}'/'segments',v3.identity(row),limit=640,eos=v3.EOS)
    prior=v3.read(d/'prior.json'); st=v3.verify(seg,prior,trusted_manifest_sha256=att['prior_manifest_sha256'])
    require(st['stop'] is None and len(st['tokens'])==g['start_decision'] and not (seg.root.parent/'terminal.json').exists(), 'prefix or terminal drift')
    return d,att,row,g,seg


def worker(v3, p, cid, slot, admission, admission_sha):
    """Actual scientific body follows V3 worker; authentication/lease entry external."""
    d,att,row,g,seg=bind_attempt(v3,p,cid,slot,admission_sha)
    original,plan,c,ev,tok,spec,report,pins=v3.prepare(); q=ev[row['group']]
    lease=original.validate_lease(att['batch']); end=min(v3.deadline(lease),att['outer_deadline_epoch'])
    def remaining():return end-time.time()
    require(remaining()>g['scenario_seconds']+900,'insufficient time before load')
    # Exclusive durable marker is written before CUDA initialization.
    exclusive(d/'worker-attempt.json',canonical(dict(attempt_sha256=v3.sha(att),lease=lease)))
    start=time.monotonic();torch=original.torch
    torch.cuda.init();torch.cuda.reset_peak_memory_stats();original.mem()
    arm=next(x for x in plan['arms'] if x['id']==row['arm'])
    m,decode,path=original.model_load(c);adapter=None
    if arm['updates']:
        ck=v3.STAGE/'runs'/arm['id']/'22.pt'
        require(original.hash_file(ck)==row['checkpoint_sha256'],'checkpoint drift')
        state=torch.load(ck,map_location='cpu',weights_only=True)
        require(state['arm']==arm['id'] and state['update']==22 and state['plan_sha256']==v3.base.PLAN,'adapter state')
        adapter=original.WindowAdapter().cuda().eval();adapter.load_state_dict(state['adapter'])
    frozen={n:(v,v._version) for n,v in m.named_buffers()}
    weights={n:(v,v._version) for n,v in adapter.named_parameters()} if adapter else {}
    flags=dict(tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,deterministic=torch.are_deterministic_algorithms_enabled(),dtype=str(torch.get_default_dtype()))
    require(flags==admission['math_flags'],'math flags drift')
    def greedy(ids,n,eos):
        r=original.greedy(m,decode,adapter,arm,ids,n,eos)
        require(all(v._version==ver for v,ver in list(frozen.values())+list(weights.values())),'mutable model state')
        return r
    result=v3.run_group(seg,q['ids'],g,greedy,original.mem,remaining,score=lambda hyp:v3.metric_call(hyp,q['reference'])['chrf2pp'],decode=lambda ids:tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False))
    require(original.hash_file(path)==plan['base_sha256'],'base drift')
    terminal=result['terminal'];th=None
    if terminal is not None:
        terminal['metric_sha256']=v3.METRIC_PIN;f=seg.root.parent/'terminal.json';v3.write(f,terminal);th=v3.file_hash(f)
    mem=original.mem();elapsed=time.monotonic()-start;v3.check_resource(mem,elapsed,g['scenario_seconds'])
    v3.write(d/'worker.json',dict(attempt_sha256=v3.sha(att),lease=lease,batch=att['batch'],manifest=result['manifest'],segments=result['segments'],terminal_sha256=th,memory=mem,load_inclusive_seconds=elapsed,math_flags=flags,metric_sha256=v3.METRIC_PIN))
