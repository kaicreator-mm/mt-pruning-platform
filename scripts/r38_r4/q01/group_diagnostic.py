"""Q01 group-cluster paired diagnostic; independent admission is external.
Estimates mean group-level sentence chrF++ delta, NOT corpus chrF++.
"""
import random,math
from collections import defaultdict
from termination_screen import compare_pair,DIRECTIONS

PANELS=('fresh','retention')

def summarize(base,candidate,*,draws=2000,seed=20261213):
    if type(draws) is not int or not 100<=draws<=10000 or type(seed) is not int:
        raise ValueError('bootstrap configuration')
    def index(rows):
        out={}
        for r in rows:
            k=r['token_record_sha256']
            if not k or k in out or r['panel'] not in PANELS or not r['group_id']:
                raise ValueError('invalid row identity')
            out[k]=r
        return out
    a,b=index(base),index(candidate)
    if not a or a.keys()!=b.keys():raise ValueError('unmatched panel')
    cells=defaultdict(list);panel_groups={}
    for k in sorted(a):
        x,y=a[k],b[k]
        for field in ('panel','group_id'):
            if x[field]!=y[field]:raise ValueError('group or panel mismatch')
        if panel_groups.setdefault(x['group_id'],x['panel'])!=x['panel']:
            raise ValueError('group crosses panels')
        p=compare_pair(x,y)
        if any(type(z.get('digit_multiset_diff')) is not bool for z in (x,y)):
            raise ValueError('missing digit diagnostic')
        cells[x['panel'],p['direction']].append((x['group_id'],p,y['digit_multiset_diff'] and not x['digit_multiset_diff']))
    out={}
    for panel in PANELS:
        out[panel]={}
        for direction in DIRECTIONS:
            rows=cells[panel,direction]
            if not rows:raise ValueError('missing panel direction')
            groups=defaultdict(list)
            for g,p,_ in rows:groups[g].append(p)
            complete=[sum(p['eligible_delta'] for p in ps)/len(ps) for g,ps in sorted(groups.items()) if all(p['complete_pair'] for p in ps)]
            n=len(complete);m=sum(complete)/n if n else None;ci=None
            # A partial panel is diagnostic only; do not estimate an interval by
            # silently dropping incomplete groups. A single group has no interval.
            if n==len(groups) and n>=2:
                rng=random.Random(seed)
                values=sorted(sum(rng.choice(complete) for _ in range(n))/n for _ in range(draws))
                ci=[values[math.floor(.025*(draws-1))],values[math.ceil(.975*(draws-1))]]
            out[panel][direction]={'rows':len(rows),'groups':len(groups),'complete_groups':n,
                'incomplete_rows':sum(not p['complete_pair'] for _,p,_ in rows),
                'new_digit_errors':sum(d for _,_,d in rows),
                'mean_group_sentence_delta_complete_only':m,'bootstrap_95_group_percentile':ci,
                'all_complete':n==len(groups),'interval_is_exploratory':True}
    return {'scope':'PAIRED_GROUP_SENTENCE_DIAGNOSTIC_ONLY','panels':out,'draws':draws,
        'seed':seed,'corpus_chrfpp':None,'promotion_eligible':False}
