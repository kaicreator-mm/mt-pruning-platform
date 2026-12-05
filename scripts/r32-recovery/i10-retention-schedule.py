"""Matched schedule: reuse accepted recovery schedule, cycle one retained source/direction."""
from collections import Counter
DIRS=('zh-my','my-zh')

def retention_schedule(recovery_steps, recovery_rows, retain_rows):
    if not recovery_steps or len(recovery_rows)!=len({r['id'] for r in recovery_rows}) or len(retain_rows)!=len({r['id'] for r in retain_rows}):
        raise ValueError('empty schedule or duplicate ID')
    by={r['id']:r for r in recovery_rows}
    keep={r['id']:r for r in retain_rows}
    if set(by)&set(keep) or {r['article'] for r in recovery_rows}&{r['article'] for r in retain_rows}:
        raise ValueError('recovery/retention source overlap')
    pools={d:sorted(i for i,r in keep.items() if r['direction']==d) for d in DIRS}
    if sum(map(len,pools.values()))!=len(keep) or any(not v for v in pools.values()):
        raise ValueError('retention direction')
    steps=[]
    for j,ids in enumerate(recovery_steps):
        if len(ids)!=2 or Counter(by[i]['direction'] for i in ids)!=Counter(DIRS):
            raise ValueError('recovery direction')
        steps.append(dict(recovery=list(ids),retention=[pools[d][j%len(pools[d])] for d in DIRS]))
    if {i for t in steps for i in t['recovery']}!=set(by) or {i for t in steps for i in t['retention']}!=set(keep):
        raise ValueError('incomplete source coverage')
    counts=Counter(i for t in steps for i in t['retention'])
    assert all(max(counts[i] for i in p)-min(counts[i] for i in p)<=1 for p in pools.values())
    return steps,dict(counts)

def selftest():
    # Actual frozen schedule has 11 paired steps, 9/11 recovery sources and 3/4 retention sources.
    recovery=[{'id':f'{d}-r{i}','direction':d,'article':f'{d}-r{i}'} for d,n in zip(DIRS,(9,11)) for i in range(n)]
    keep=[{'id':f'{d}-k{i}','direction':d,'article':f'{d}-k{i}'} for d,n in zip(DIRS,(3,4)) for i in range(n)]
    steps=[[f'{d}-r{j%n}' for d,n in zip(DIRS,(9,11))] for j in range(11)]
    result,counts=retention_schedule(steps,recovery,keep)
    assert len(result)==11 and sorted(counts.values())==[2,3,3,3,3,4,4]
    assert all(len(t['recovery'])==len(t['retention'])==2 for t in result)
    try: retention_schedule(steps,recovery,keep+recovery[:1]);raise AssertionError('overlap not detected')
    except ValueError: pass
    print('PASS: 11 paired steps, coverage 20+7, visits balanced, overlap rejected',counts)
if __name__=='__main__': selftest()
