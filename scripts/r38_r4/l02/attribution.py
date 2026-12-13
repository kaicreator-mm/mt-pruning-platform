"""L02 four-arm matched development attribution; no promotion authority."""
from termination_screen import compare_pair,DIRECTIONS
ARMS=('BASE','BARE_REPEAT','NONREPEAT_ADAPTER','REPEAT_ADAPTER')
def analyze(arms):
    if set(arms)!=set(ARMS):raise ValueError('four arms required')
    idx={}
    for name,rows in arms.items():
        m={}
        for r in rows:
            k=r['token_record_sha256']
            if k in m:raise ValueError('duplicate row')
            m[k]=r
        idx[name]=m
    keys=idx['BASE'].keys()
    if not keys or any(m.keys()!=keys for m in idx.values()):raise ValueError('panel mismatch')
    result=[]
    for key in sorted(keys):
        b,r,n,l=(idx[a][key] for a in ARMS)
        comparisons={k:compare_pair(x,y) for k,x,y in [('bare_repeat',b,r),('nonrepeat_adapter',b,n),('repeat_adapter',r,l),('total_repeat_adapter',b,l)]}
        complete=all(p['complete_pair'] for p in comparisons.values())
        delta={k:p['diagnostic_delta'] for k,p in comparisons.items()}
        digit_flags=[x.get('digit_multiset_diff') for x in (b,r,n,l)]
        if any(type(v) is not bool for v in digit_flags):raise ValueError('digit flag required')
        result.append({'direction':b['direction'],'all_complete':complete,
          'diagnostic_deltas':delta,'interaction':delta['repeat_adapter']-delta['nonrepeat_adapter'] if complete else None,
          'eligible_deltas':delta if complete else None,'digit_flags':dict(zip(ARMS,digit_flags)),
          'new_digit_error':(digit_flags[2] and not digit_flags[0]) or (digit_flags[3] and not digit_flags[1]),
          'same_output':{k:p['same_output'] for k,p in comparisons.items()},
          'semantic_status':'PENDING_SOURCE_GROUNDED_REVIEW'})
    directions={}
    for d in DIRECTIONS:
        rows=[p for p in result if p['direction']==d]
        if not rows:raise ValueError('missing direction')
        complete=[p for p in rows if p['all_complete']]
        directions[d]={'rows':len(rows),'complete_rows':len(complete),'new_digit_errors':sum(p['new_digit_error'] for p in rows),
          'mean_interaction_complete_rows':sum(p['interaction'] for p in complete)/len(complete) if complete else None}
    return {'scope':'DEVELOPMENT_ONLY_FOUR_ARM_DIAGNOSTIC','directions':directions,'rows':result,'promotion_eligible':False}
