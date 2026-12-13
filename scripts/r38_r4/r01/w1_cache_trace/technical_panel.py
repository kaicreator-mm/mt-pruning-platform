import json
from fit_witness_input import bind_rows
from packed_entry import digest,need
def choose(root,b,contract,fit):
    _,old=bind_rows(b['plan'],contract,fit)
    excluded={r['token_record_sha256'] for r in old}
    for n in ('response-training-v1','response-training-v2','ng-core-pilot-v1','ng-matched-v2','generation-probe-v1','generation-probe-v2','joint-probe-v1'):
        q=json.loads((root/f'r38-r3-{n}-01/worker/panel.json').read_bytes())
        excluded.update(x['token_record_sha256'] for k in ('train','probe','rows','generation') for x in q.get(k,[]))
    for n,h in [('memory','f422866c540c92edcc2003be0b842e0c15f039ea26da4002ce3e49d659727495'),('loop','44296e4f744ca231d85a7decbfb862ab8bbd31354dcd11563dc6945eb8639083')]:
        f=root/f'r38-r4-w1-{n}-v1/cpu-preflight.json'
        need(digest(f)==h,'panel identity')
        q=json.loads(f.read_bytes())
        excluded.update(x['token_record_sha256'] for k in ('train','probe','generation') for x in q[k])
    new=[]
    for direction in ('my-zh','zh-my'):
        pool=sorted((len(v['ids']),g,v) for g,v in fit.items() if v['direction']==direction and v['token_record_sha256'] not in excluded and 32<=len(v['ids'])<=512)
        need(bool(pool),'new tech row unavailable')
        new.append(dict(group=pool[0][1],**pool[0][2]))
    need(len(old)==2 and len({r['token_record_sha256'] for r in old+new})==4,'technical panel')
    return old+new
