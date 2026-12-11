"""Validate predeclared CORE_LIMITED witness rows from verified fit-only records.
Pure validation only; no source reads, model loads or live admission.
"""
import hashlib
import json
import math
import re

ROLE='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0'
PLAN='ae76b29ca2d19a73ce0716790d6ca1f79689720fd51db20bcb0b43f6b3889802'
DIRECTIONS={'my-zh','zh-my'}
ARMS=['SINGLE','SHARED','PAR_ROUTER','LOOP_ROUTER']

def need(ok,reason):
    if not ok:raise ValueError(reason)

def canon(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def sha(x):return hashlib.sha256(x).hexdigest()

def valid_digest(x):return isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) is not None

def validate_plan(plan):
    need(type(plan) is dict and set(plan)=={'scope','window','axis','rank','arms','seed','atol','rtol','rows','max_context','source_role_sha256','source_plan_sha256'},'exact plan schema')
    need(plan['scope']=='CORE_LIMITED' and plan['window']=='L3' and plan['axis']=='router' and plan['rank']==4 and plan['arms']==ARMS,'fixed hypothesis')
    need(plan['source_role_sha256']==ROLE and plan['source_plan_sha256']==PLAN,'inherited role/plan identity')
    need(type(plan['seed']) is int and 0<=plan['seed']<2**31,'seed')
    need(all(type(plan[k]) in (int,float) and math.isfinite(plan[k]) and plan[k]>=0 for k in ('atol','rtol')),'tolerances')
    need(type(plan['max_context']) is int and 2<=plan['max_context']<=2048,'context')
    rows=plan['rows']
    need(type(rows) is list and 2<=len(rows)<=110,'row bound')
    seen=set();dirs=set()
    for row in rows:
        need(type(row) is dict and set(row)=={'group','direction','token_record_sha256','tokens','response_start'},'row schema')
        g=row['group']
        need(type(g) is str and g.startswith('ALT_ARTICLE:') and g not in seen,'unique fit group')
        need(row['direction'] in DIRECTIONS and valid_digest(row['token_record_sha256']),'direction/token identity')
        need(type(row['tokens']) is int and type(row['response_start']) is int and 0<row['response_start']<row['tokens']<=plan['max_context'],'response/context boundary')
        seen.add(g);dirs.add(row['direction'])
    need(dirs==DIRECTIONS,'bidirectional fit witnesses')
    return sha(canon(plan))

def bind_rows(plan,contract,fit):
    """Caller must verify source role/data bytes and authenticate actual JIT."""
    p=validate_plan(plan)
    allowed=[x for x in contract['rows'] if x['role']=='fit']
    need(len(allowed)==110 and len(fit)==110,'ALT110 scope')
    table={x['group']:x for x in allowed}
    need(len(table)==110 and set(fit)==set(table),'role coverage')
    need(all(x['train_allowed'] is True and x['protected'] is False and x['source_id'].startswith('ALT:') for x in allowed),'fit rights')
    out=[]
    for r in plan['rows']:
        g=r['group']
        need(g in table,'group not admitted')
        a=table[g];v=fit[g];ids=v['ids'];st=v['start']
        need(type(ids) is list and len(ids)>=2 and all(type(t) is int and 0<=t<120832 for t in ids) and ids[-1]==120025,'original token geometry/EOS')
        need(type(st) is int and st==r['response_start'] and len(ids)==r['tokens'],'fixed boundary')
        h=sha(canon(ids))
        need(h==r['token_record_sha256']==v['token_record_sha256']==a['token_record_sha256'],'fixed token record')
        need(r['direction']==v['direction']==a['direction'] and len(ids)==a['tokens'] and len(ids)-st==a['response_tokens'],'role metadata')
        out.append(dict(group=g,direction=r['direction'],ids=list(ids),start=st,token_record_sha256=h))
    return p,out
