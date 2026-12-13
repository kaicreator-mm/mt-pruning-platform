import json
from core_panel import select as memory_panel,meta
from fit_witness_input import bind_rows
from packed_entry import need,digest
def select(root,b,contract,fit):
    pre=root/'r38-r4-w1-memory-v1/cpu-preflight.json'
    need(digest(pre)=='f422866c540c92edcc2003be0b842e0c15f039ea26da4002ce3e49d659727495','memory panel pin')
    mp=json.loads(pre.read_bytes())
    _,prior=bind_rows(b['plan'],contract,fit)
    excluded={r['token_record_sha256'] for r in prior}
    for name in ('response-training-v1','response-training-v2','ng-core-pilot-v1','ng-matched-v2','generation-probe-v1','generation-probe-v2','joint-probe-v1'):
        q=json.loads((root/f'r38-r3-{name}-01/worker/panel.json').read_bytes())
        excluded.update(x['token_record_sha256'] for k in ('train','probe','rows','generation') for x in q.get(k,[]))
    idx={v['token_record_sha256']:dict(group=g,**v) for g,v in fit.items()}
    train=[idx[x['token_record_sha256']] for x in mp['train']]
    need([meta(r) for r in train]==mp['train'],'exact shared fit train')
    need(not excluded.intersection(r['token_record_sha256'] for r in train),'old panel overlap')
    excluded.update(x['token_record_sha256'] for k in ('train','probe','generation') for x in mp[k])
    pools={d:sorted((len(v['ids'])-v['start'],len(v['ids']),g,v) for g,v in fit.items() if v['direction']==d and v['token_record_sha256'] not in excluded and len(v['ids'])<=512) for d in ('my-zh','zh-my')}
    counts={d:len(v) for d,v in pools.items()};need(min(counts.values())>=3,'fresh probe shortage')
    def pick(a,z):return [dict(group=pools[d][j][2],**pools[d][j][3]) for j in range(a,z) for d in ('my-zh','zh-my')]
    gen,probe=pick(0,1),pick(1,3)
    need(len(train)==12 and len({r['group'] for r in train+gen+probe})==18,'disjoint roles')
    return train,probe,gen,counts
