"""CPU-only prospective grouping and cost scenario; never dispatches evaluation."""
import math
from collections import Counter
from segments import require,sha
from direct_feasibility import HISTORICAL_SECONDS_PER_POSITION,SAFETY_FACTOR,OVERHEAD_SECONDS
CAP=640
QUANTUM=16
LEASE_HARD_SECONDS=10800
LEASE_PLANNING_SECONDS=9000
# Fixed, pre-output resource grouping. Stress is NOT a calibrated bound.
def groups(row,cap=CAP,stress=True):
    require(type(cap)==int and 1<=cap<=CAP and cap%QUANTUM==0,'fixed quantum')
    prompt=row['prompt_tokens'];visits=row['routed_expert_visits_per_token']
    require(type(prompt)==int and 0<prompt<=1408 and visits in (376,384,408),'frozen prompt/arm')
    out=[];group=None
    for start in range(0,cap,QUANTUM):
        lens=range(prompt+start,prompt+start+QUANTUM)
        positions=sum(lens);pairs=sum(x*(x+1)//2 for x in lens)
        linear=SAFETY_FACTOR*HISTORICAL_SECONDS_PER_POSITION*visits/376*positions
        cost=linear*max(1,2*pairs/positions/152) if stress else linear
        require(math.isfinite(cost) and cost>0 and cost+OVERHEAD_SECONDS<=LEASE_PLANNING_SECONDS,'single segment exceeds scenario interval')
        if group is None or group['scenario_seconds']+cost>LEASE_PLANNING_SECONDS:
            group=dict(start_decision=start,end_decision_exclusive=start,segments=0,scenario_seconds=float(OVERHEAD_SECONDS),max_segment_scenario_seconds=0.)
            out.append(group)
        group['end_decision_exclusive']=start+QUANTUM
        group['segments']+=1
        group['scenario_seconds']+=cost
        group['max_segment_scenario_seconds']=max(group['max_segment_scenario_seconds'],cost)
    for g in out:
        for k in ('scenario_seconds','max_segment_scenario_seconds'):g[k]=round(g[k],6)
    require(sum(g['segments'] for g in out)==cap//QUANTUM and out[-1]['end_decision_exclusive']==cap,'coverage')
    return out
def plan(meta):
    rows=meta['rows']
    require(len(rows)==192 and [r['index'] for r in rows]==list(range(1,193)),'canonical schedule')
    require(Counter(r['role'] for r in rows)=={'calibration':96,'selection':96} and all(r['role']==('calibration' if i<96 else 'selection') for i,r in enumerate(rows)),'phase')
    require(len({(r['arm'],r['group']) for r in rows})==192,'unique requests')
    result=[]
    for r in rows:
        require(r['decision_cap']==CAP and not r['time_bound_qualified'] and not r['memory_bound_qualified'],'unchanged unqualified input')
        gs=groups(r)
        result.append(dict(index=r['index'],arm=r['arm'],group=r['group'],role=r['role'],direction=r['direction'],request_sha256=r['request_sha256'],prompt_ids_sha256=r['prompt_ids_sha256'],checkpoint_sha256=r['checkpoint_sha256'],runtime_sha256=r['runtime_sha256'],prompt_tokens=r['prompt_tokens'],lease_groups=gs))
    scenario=[]
    for n in (64,128,256,640):
        for mode in ('linear','stress'):
            gs=[g for r in rows for g in groups(r,n,stress=mode=='stress')]
            scenario.append(dict(hypothetical_decisions_per_request=n,mode=mode,lease_groups=len(gs),scenario_hours=sum(g['scenario_seconds'] for g in gs)/3600,max_segment_scenario_seconds=max(g['max_segment_scenario_seconds'] for g in gs)))
    return dict(status='PROPOSED_RESOURCE_GROUPING_NOT_AUTHORIZED_OR_QUALIFIED',input_rows_sha256=sha(rows),decision_cap=CAP,segment_quantum=QUANTUM,maximum_request_slots=192,mathematical_maximum_segment_slots=7680,mathematical_maximum_decision_slots=122880,lease_hard_seconds=LEASE_HARD_SECONDS,planning_scenario_seconds=LEASE_PLANNING_SECONDS,planning_safety_margin_seconds=LEASE_HARD_SECONDS-LEASE_PLANNING_SECONDS,maximum_planned_lease_groups=sum(len(r['lease_groups']) for r in result),scenarios=scenario,rows=result,limits='Uncalibrated screening scenarios only. Not time/memory bounds, executable lease/wall authority, or a guarantee of complete panel. EOS can end a request early; no output-dependent cohort/cap/quantum changes. Require actual qualified resource checks and separately approved finite aggregate caps before dispatch; incomplete/failure HOLD.')
