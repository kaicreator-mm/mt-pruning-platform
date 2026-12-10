"""Metadata-only full-request feasibility screen; no GPU/generation authority.
Observed rates are screening proxies, never certified upper bounds.
"""
import math
from collections import Counter
from request_registry import schedule
from segments import require,sha
CAP=640
CONTEXT=2048
LEASE_SECONDS=10800
# Historical actual two original full-prefix forwards, 150+151 positions.
HISTORICAL_SECONDS_PER_POSITION=10.000551668999833/301
# Explicit conservative engineering scenario, not measured latency bound.
# Fixed 300s includes loading/validation/scoring/release/safety overhead;
# scale historical proxy by routed block visits and a context-sensitive
# factor relative to 151 positions. Reject unsupported actual guarantees.
OVERHEAD_SECONDS=300
SAFETY_FACTOR=1.25
def work(prompt,decisions=CAP):
    require(type(prompt)==int and 0<prompt<=CONTEXT-CAP and type(decisions)==int and 1<=decisions<=CAP,'context/cap')
    positions=decisions*prompt+decisions*(decisions-1)//2
    # causal attention proxy: triangular positions per forward.
    attention_pairs=sum((prompt+i)*(prompt+i+1)//2 for i in range(decisions))
    return positions,attention_pairs
def screen(plan,ev,checkpoint_pins,runtime_pin):
    rows=[];arms={a['id']:a for a in plan['arms']}
    require(len(checkpoint_pins)==5,'final checkpoint set')
    for q in schedule(plan):
        x=ev[q['group']]
        require(x['role']==q['role'] and x['direction']==q['direction'] and x['request_sha256']==q['request_sha256'],'original eval identity')
        ids=x['ids'];require(isinstance(ids,list) and all(type(v)==int and 0<=v<120832 for v in ids),'prompt identity')
        n=len(ids);p,a=work(n)
        arm=arms[q['arm']];extra=arm['extra_physical_block_visits'];require(extra in (0,1,4),'window visits')
        ratio=(47+extra)/47
        linear=p*HISTORICAL_SECONDS_PER_POSITION*ratio
        # Use max of linear and attention-scaled scenario. This is deliberately
        # a stress scenario, not an assertion attention dominates real kernels.
        attention=p*HISTORICAL_SECONDS_PER_POSITION*ratio*(2*a/p/152)
        stress=OVERHEAD_SECONDS+SAFETY_FACTOR*max(linear,attention)
        rows.append(dict(**q,prompt_tokens=n,prompt_ids_sha256=sha(ids),checkpoint_sha256=checkpoint_pins[q['arm']] if arm['updates'] else plan['base_sha256'],runtime_sha256=runtime_pin,decision_cap=CAP,max_forward_context=n+CAP-1,maximum_contract_context=n+CAP,block_visits_per_token=48+extra,routed_expert_visits_per_token=8*(47+extra),full_prefix_positions=p,causal_attention_pairs=a,maximum_routed_expert_calls=p*8*(47+extra),linear_scenario_seconds=round(linear,3),engineering_stress_scenario_seconds=round(stress,3),linear_plus_overhead_exceeds_lease=linear+OVERHEAD_SECONDS>LEASE_SECONDS,stress_exceeds_lease=stress>LEASE_SECONDS,time_bound_qualified=False,memory_bound_qualified=False,disposition='HOLD_UNQUALIFIED_ENVELOPE'))
    require(len(rows)==192 and len({(x['arm'],x['group']) for x in rows})==192,'all-request cardinality')
    summary=dict(status='HOLD_ALL_REQUEST_FEASIBILITY_NOT_ESTABLISHED',requests=192,qualified=0,linear_plus_overhead_exceeds_lease=sum(r['linear_plus_overhead_exceeds_lease'] for r in rows),stress_exceeds_lease=sum(r['stress_exceeds_lease'] for r in rows),prompt_tokens_min=min(r['prompt_tokens'] for r in rows),prompt_tokens_max=max(r['prompt_tokens'] for r in rows),max_context=max(r['maximum_contract_context'] for r in rows),max_full_prefix_positions=max(r['full_prefix_positions'] for r in rows),total_full_prefix_positions=sum(r['full_prefix_positions'] for r in rows),linear_scenario_hours=sum(r['linear_scenario_seconds'] for r in rows)/3600,stress_scenario_hours=sum(r['engineering_stress_scenario_seconds'] for r in rows)/3600,lease_seconds=LEASE_SECONDS,overhead_scenario_seconds=OVERHEAD_SECONDS,safety_scenario_factor=SAFETY_FACTOR,baseline_rate=HISTORICAL_SECONDS_PER_POSITION,per_arm={k:dict(rows=sum(r['arm']==k for r in rows),linear_exceeds=sum(r['arm']==k and r['linear_plus_overhead_exceeds_lease'] for r in rows),stress_exceeds=sum(r['arm']==k and r['stress_exceeds_lease'] for r in rows)) for k in arms},limits='Scenario only, not measured or certified time/memory upper bound. Short V2 baseline peak11002MiB and 12-decision timing cannot bound full cap, trained arms, allocator, attention, or OS/lease overhead. No requests authorized, no raw texts/predictions.')
    return dict(summary=summary,rows=rows)
