"""Pure CPU core for one scientific request over successful leased groups.
No dispatch authority. Private tokens remain in Segments; seals are metadata.
"""
import hashlib,math,time
from segments import Segments,require,sha,read,write,sync,MAX_SEGMENT
from receipt_binding import file_hash,manifest,verify
WALL_CAP=168*3600
LEASE_CAP=384
REQUEST_CAP=192
DECISION_CAP=640
SEGMENT_CAP=7680
GPU_CAP=15000
EOS=120025

def budget(elapsed,used,requests,segments,decisions,lease_seconds=10800,*,completed):
    require(all(type(x)==int and x>=0 for x in (used,requests,segments,decisions)),'budget accounting')
    require(used<LEASE_CAP and 1<=requests<=REQUEST_CAP and segments<SEGMENT_CAP and decisions<REQUEST_CAP*DECISION_CAP,'aggregate budget')
    require(type(completed)==int and 0<=completed<REQUEST_CAP and requests==completed+1,'completed/request accounting')
    require(LEASE_CAP-used>=REQUEST_CAP-completed,'minimum remaining completion capacity')
    require(math.isfinite(elapsed) and 0<=elapsed<WALL_CAP and elapsed+lease_seconds+300<=WALL_CAP,'aggregate wall bound')

def progress(elapsed,used,completed):
    """Observed resource extrapolation, not a guaranteed remaining-work bound.
    Evaluate at complete matched-group boundaries only; fail conservatively
    if the observed average projects exhaustion. Never select a partial winner.
    """
    require(math.isfinite(elapsed) and elapsed>=0 and type(used)==int and used>=0 and type(completed)==int and 0<=completed<=192,'progress inputs')
    x=dict(elapsed_seconds=elapsed,used_leases=used,completed_requests=completed,minimum_remaining_leases=192-completed)
    if completed:
        x.update(observed_projection_wall_seconds=elapsed*192/completed,observed_projection_leases=used*192/completed)
    if completed and completed%6==0:
        require(x['observed_projection_wall_seconds']<=WALL_CAP and x['observed_projection_leases']<=LEASE_CAP,'observed matched-group resource projection exceeds allocation')
    return x

def check_resource(memory,elapsed,maximum):
    a=memory['peak_allocated_mib'];r=memory['peak_reserved_mib']
    require(all(math.isfinite(x) for x in (a,r,elapsed,maximum)) and 0<a<=r<=GPU_CAP and 0<=elapsed<=maximum,'observed resource bound')

def run_group(seg,prompt,group,greedy,mem,remaining,*,clock=time.monotonic,score=None,decode=None):
    """One already reserved leased group. Every successful segment is durable.
    LENGTH at16 is suspension, EOS or global640 is the only scoring terminal.
    A failure leaves the attempt and never retries. remaining() is hard lease
    and outer wall remaining, not a forecast.
    """
    s=seg.state();require(s['stop'] is None and len(s['tokens'])==group['start_decision'],'group boundary')
    require(group['end_decision_exclusive']<=DECISION_CAP and group['end_decision_exclusive']-group['start_decision']==MAX_SEGMENT*group['segments'],'group scope')
    visits=seg.identity['routed_expert_visits_per_token'];limit=group['max_segment_scenario_seconds']
    evidence=[]
    for _ in range(group['segments']):
        require(remaining()>limit+900,'insufficient remaining hard lease/wall time')
        t=clock()
        def transition(ids,n,eos):
            tokens,stop,calls=greedy(ids,n,eos)
            decisions=len(tokens)+int(stop=='EOS')
            require(calls==visits*(decisions*len(ids)+decisions*(decisions-1)//2),'routed visit arithmetic')
            check_resource(mem(),clock()-t,limit)
            return tokens,stop,calls
        before=len(s['tokens']);s=seg.run_next(prompt,transition,clock=clock)
        m=mem();elapsed=clock()-t;check_resource(m,elapsed,limit)
        evidence.append(dict(segment=s['segments'],decisions=len(s['tokens'])-before+int(s['stop']=='EOS'),memory=m,wall_seconds=elapsed))
        if s['stop'] is not None:break
    require(s['stop'] is not None or len(s['tokens'])==group['end_decision_exclusive'],'incomplete planned group')
    terminal=None
    if s['stop'] is not None:
        require(remaining()>300 and score is not None and decode is not None,'terminal scoring scope/time')
        hyp=decode(s['tokens']);metric=score(hyp)
        require(isinstance(hyp,str) and math.isfinite(metric) and 0<=metric<=100,'terminal metric')
        terminal=dict(stop=s['stop'],prediction=hyp,prediction_sha256=hashlib.sha256(hyp.encode()).hexdigest(),prediction_tokens=s['tokens'],chrf2pp=metric,forward_routed_expert_calls=s['calls'],semantic_guards='PENDING_INDEPENDENT_REFERENCE_REVIEW')
    return dict(manifest=manifest(seg),segments=evidence,terminal=terminal)

def reconcile(seg,group,att,worker,releases,prior_manifest,prior_pin):
    """Verify release and independently reconstruct all newly appended receipts."""
    require(sha(prior_manifest)==prior_pin and att['prior_manifest_sha256']==prior_pin,'prior pin')
    require(worker['attempt_sha256']==sha(att) and worker['batch']==att['batch'],'attempt binding')
    m=manifest(seg);require(worker['manifest']==m,'worker manifest drift')
    # Previous bytes must still be exactly those retained by controller.
    require(all(m['files'].get(k)==v for k,v in prior_manifest['files'].items()),'prior prefix bytes drift')
    st=verify(seg,m,trusted_manifest_sha256=sha(m))
    require(m['segment_count']-prior_manifest['segment_count']==len(worker['segments']) and 1<=len(worker['segments'])<=group['segments'],'group segment count')
    require(st['stop'] is not None or len(st['tokens'])==group['end_decision_exclusive'],'group not complete')
    require((st['stop'] is None)==(worker['terminal_sha256'] is None),'terminal binding')
    observed=0;prefix=att['prompt_tokens']+group['start_decision']
    for i,e in enumerate(worker['segments'],prior_manifest['segment_count']+1):
        require(e['segment']==i,'segment receipt sequence')
        r=read(seg.root/f'{i:03}.result.json');n=len(r['tokens'])+int(r['stop']=='EOS')
        require(e['decisions']==n and r['forward_routed_expert_calls']==seg.identity['routed_expert_visits_per_token']*(n*prefix+n*(n-1)//2),'decision/visit receipt drift')
        check_resource(e['memory'],e['wall_seconds'],group['max_segment_scenario_seconds'])
        prefix+=len(r['tokens']);observed+=n
    rr=[r for r in releases if r.get('event')=='release' and r.get('unit')==worker['lease']]
    require(len(rr)==1 and rr[0]['batch']==att['batch'] and rr[0]['project']=='mt-pruning-platform' and rr[0]['kind']=='gpu' and rr[0]['rc']==0 and rr[0]['tree_terminated'] is True and 0<rr[0]['wall_ms']<=10800*1000,'actual release')
    check_resource(worker['memory'],worker['load_inclusive_seconds'],10800)
    return dict(manifest=m,manifest_sha256=sha(m),release_sha256=sha(rr[0]),lease=worker['lease'],batch=att['batch'],actual_decisions=observed,segments=len(worker['segments']),terminal_sha256=worker['terminal_sha256'],actual_lease_wall_ms=rr[0]['wall_ms'],memory=worker['memory'],load_inclusive_seconds=worker['load_inclusive_seconds'])
