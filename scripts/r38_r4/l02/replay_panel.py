"""L02 fixed development replay from L01; never a fresh or independent panel."""
import hashlib,json,re
from pathlib import Path
from collections import Counter
DIRECTIONS=('my-zh','zh-my')
PANEL_SHA='44296e4f744ca231d85a7decbfb862ab8bbd31354dcd11563dc6945eb8639083'
ROLES={'train':6,'probe':2,'generation':1}
HEX=re.compile(r'[0-9a-f]{64}')
def digest(b):return hashlib.sha256(b).hexdigest()
def meta(r):
    return {'group_sha256':digest(r['group'].encode()),'direction':r['direction'],'response_tokens':len(r['ids'])-r['start'],'prompt_tokens':r['start'],'token_record_sha256':r['token_record_sha256']}
def plan(raw,expected_sha=PANEL_SHA):
    if digest(raw)!=expected_sha:raise ValueError('development panel identity')
    j=json.loads(raw)
    seen=set();groups=set();out={}
    for role,n in ROLES.items():
        rows=j[role]
        if len(rows)!=2*n or Counter(x['direction'] for x in rows)!=Counter({d:n for d in DIRECTIONS}):
            raise ValueError('role or directional count')
        for x in rows:
            if set(x)!=set(('group_sha256','direction','response_tokens','prompt_tokens','token_record_sha256')):
                raise ValueError('metadata schema')
            tok,g=x['token_record_sha256'],x['group_sha256']
            if not HEX.fullmatch(tok) or not HEX.fullmatch(g) or tok in seen or g in groups:
                raise ValueError('duplicate token/group or invalid hash')
            if any(type(x[k]) is not int or x[k]<=0 for k in ('prompt_tokens','response_tokens')) or x['prompt_tokens']+x['response_tokens']>512:
                raise ValueError('token geometry')
            seen.add(tok);groups.add(g)
        out[role]=rows
    return {'scope':'CORE_LIMITED_REUSED_DEVELOPMENT_ONLY','source_panel_sha256':expected_sha,'fresh':False,'independent':False,'promotion_eligible':False,'roles':out}
def bind_fit(raw,fit):
    p=plan(raw);idx={}
    for g,v in fit.items():
        h=v['token_record_sha256']
        if h in idx:raise ValueError('duplicate fit token')
        idx[h]=dict(group=g,**v)
    out={}
    for role,rows in p['roles'].items():
        out[role]=[]
        for m in rows:
            r=idx.get(m['token_record_sha256'])
            if r is None or meta(r)!=m:raise ValueError('fit identity changed')
            out[role].append(r)
    return out
if __name__=='__main__':
    import sys
    p=plan(Path(sys.argv[1]).read_bytes())
    print(json.dumps({'scope':p['scope'],'source_panel_sha256':p['source_panel_sha256'],'fresh':p['fresh'],'independent':p['independent'],'promotion_eligible':p['promotion_eligible'],'counts':{k:dict(Counter(x['direction'] for x in v)) for k,v in p['roles'].items()}},sort_keys=True))
