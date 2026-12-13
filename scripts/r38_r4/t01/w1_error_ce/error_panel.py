import json
from fit_witness_input import bind_rows,sha
from packed_entry import need,digest
def meta(r):return dict(group_sha256=sha(r['group'].encode()),direction=r['direction'],response_tokens=len(r['ids'])-r['start'],prompt_tokens=r['start'],token_record_sha256=r['token_record_sha256'])
def select(root,b,contract,fit):
    _,old=bind_rows(b['plan'],contract,fit)
    excluded={r['token_record_sha256'] for r in old}
    for name in ('response-training-v1','response-training-v2','ng-core-pilot-v1','ng-matched-v2','generation-probe-v1','generation-probe-v2','joint-probe-v1'):
        q=json.loads((root/f'r38-r3-{name}-01/worker/panel.json').read_bytes())
        excluded.update(x['token_record_sha256'] for k in ('train','probe','rows','generation') for x in q.get(k,[]))
    index={v['token_record_sha256']:dict(group=g,**v) for g,v in fit.items()}
    train=None
    for name,h in [('memory','f422866c540c92edcc2003be0b842e0c15f039ea26da4002ce3e49d659727495'),('loop','44296e4f744ca231d85a7decbfb862ab8bbd31354dcd11563dc6945eb8639083')]:
        p=root/f'r38-r4-w1-{name}-v1/cpu-preflight.json';need(digest(p)==h,'panel pin')
        q=json.loads(p.read_bytes())
        if train is None:
            train=[index[x['token_record_sha256']] for x in q['train']]
            need([meta(x) for x in train]==q['train'] and not excluded.intersection(x['token_record_sha256'] for x in train),'shared train identity')
        else:need([meta(x) for x in train]==q['train'],'shared training panel')
        excluded.update(x['token_record_sha256'] for k in ('train','probe','generation') for x in q[k])
    p=root/'r38-r4-w1-cache-trace-v1/cpu-preflight.json';need(digest(p)=='1e316a6e462773764fe59ebe1ecf726a1f8653a1cc4c5508aed6182a56eb732c','technical panel')
    excluded.update(x['token_record_sha256'] for x in json.loads(p.read_bytes())['rows'])
    pools={d:sorted((len(v['ids'])-v['start'],len(v['ids']),g,v) for g,v in fit.items() if v['direction']==d and v['token_record_sha256'] not in excluded and len(v['ids'])<=512) for d in ('my-zh','zh-my')}
    counts={d:len(v) for d,v in pools.items()};need(min(counts.values())>=3,'fresh fit panel shortage')
    def pick(a,z):return [dict(group=pools[d][j][2],**pools[d][j][3]) for j in range(a,z) for d in ('my-zh','zh-my')]
    gen,probe=pick(0,1),pick(1,3)
    need(len(train)==12 and len({x['group'] for x in train+probe+gen})==18,'panel role separation')
    return train,probe,gen,counts
