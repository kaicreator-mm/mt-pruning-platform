"""Exact CORE_LIMITED fit-only panel; exclude all prior registered R3 panels."""
import json
from pathlib import Path
from fit_witness_input import bind_rows,sha
from packed_entry import need
def select(root,b,contract,fit):
    _,prior=bind_rows(b['plan'],contract,fit)
    excluded={r['token_record_sha256'] for r in prior}
    names=('response-training-v1','response-training-v2','ng-core-pilot-v1','ng-matched-v2','generation-probe-v1','generation-probe-v2','joint-probe-v1')
    for name in names:
        p=root/f'r38-r3-{name}-01/worker/panel.json'
        q=json.loads(p.read_bytes())
        excluded.update(x['token_record_sha256'] for k in ('train','probe','rows','generation') for x in q.get(k,[]))
    pools={d:sorted((len(v['ids'])-v['start'],len(v['ids']),g,v) for g,v in fit.items() if v['direction']==d and v['token_record_sha256'] not in excluded and len(v['ids'])<=512) for d in ('my-zh','zh-my')}
    counts={d:len(v) for d,v in pools.items()}
    need(min(counts.values())>=9,'fresh CORE_LIMITED panel shortage')
    def pick(a,z):return [dict(group=pools[d][j][2],**pools[d][j][3]) for j in range(a,z) for d in ('my-zh','zh-my')]
    gen,probe,train=pick(0,1),pick(1,3),pick(3,9)
    need(len({v['group'] for v in gen+probe+train})==18,'group disjoint')
    return train,probe,gen,counts
def meta(r):return dict(group_sha256=sha(r['group'].encode()),direction=r['direction'],response_tokens=len(r['ids'])-r['start'],prompt_tokens=r['start'],token_record_sha256=r['token_record_sha256'])
