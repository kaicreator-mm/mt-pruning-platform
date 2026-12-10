"""Pure blind-packet builder for a future authorized L01 semantic review.

No file I/O, model access, selection reads, network, or review activation.
Caller must independently verify full-panel terminal and the private input
source/reference/prediction provenance before invoking with actual data.
"""
import hashlib
import hmac
import json
from collections import defaultdict

ARMS=('L3_LOOP','L3_PAR','L15_18_LOOP','L15_18_PAR','L3_RESIDUAL','FUSION_OFF')
DIRECTIONS=('my-zh','zh-my')
PLAN_SHA='47cdfb66298cccc9324e8c6f5db1b56c706730da4e9ff4652faf86a3bcaa203c'

def require(ok,why):
    if not ok: raise ValueError(why)

def sha_text(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()

def digest(value):
    return sha_text(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False))

def valid_sha(s):
    return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)

def opaque(key,domain,*parts):
    return hmac.new(key,json.dumps([domain,*parts],separators=(',',':'),ensure_ascii=False).encode('utf-8'),hashlib.sha256).hexdigest()

def build(plan_bytes,role,private_records,key,*,expected_plan_sha=PLAN_SHA):
    """Return separate reviewer packet and private mapping; neither is written.

    Input records are already provenance-verified by an independent caller.
    The optional plan digest is for synthetic unit fixtures; actual integration
    must use the default frozen digest. No data acquisition is done here.
    """
    require(role in ('calibration','selection'),'role')
    require(isinstance(key,bytes) and len(key)>=32,'private blinding key')
    require(hashlib.sha256(plan_bytes).hexdigest()==expected_plan_sha,'plan bytes')
    rows=json.loads(plan_bytes)['rows']
    require(len(rows)==192 and [r['index'] for r in rows]==list(range(1,193)),'plan shape')
    require([r['role'] for r in rows]==['calibration']*96+['selection']*96,'role order')
    expected={r['index']:r for r in rows if r['role']==role}
    groups=defaultdict(list)
    for r in expected.values():
        require(r['direction'] in DIRECTIONS and valid_sha(r['request_sha256']),'plan row')
        groups[r['group']].append(r)
    require(len(groups)==16 and all(tuple(r['arm'] for r in g)==ARMS and len({r['direction'] for r in g})==1 for g in groups.values()),'matched plan')
    require(all(sum(g[0]['direction']==d for g in groups.values())==8 for d in DIRECTIONS),'direction coverage')
    by_id={}
    for x in private_records:
        i=x['index']
        require(i in expected and i not in by_id,'wrong role, duplicate or unknown request')
        r=expected[i]
        require(all(x[k]==r[k] for k in ('role','direction','group','arm','request_sha256')),'request binding')
        require(valid_sha(x['terminal_sha256']) and valid_sha(x['prediction_sha256']),'terminal/prediction digest')
        require(all(isinstance(x[k],str) for k in ('source','reference','prediction')),'text type')
        require(bool(x['source']) and bool(x['reference']),'empty source/reference')
        require(sha_text(x['prediction'])==x['prediction_sha256'],'prediction bytes')
        by_id[i]=x
    require(set(by_id)==set(expected),'incomplete role; no partial blind packet')
    packet=[]; mapping={}
    for group,rs in groups.items():
        items=[by_id[r['index']] for r in rs]
        require(len({(x['source'],x['reference']) for x in items})==1,'matched source/reference drift')
        group_id=opaque(key,'group',expected_plan_sha,role,group)
        candidates=[]
        for x in items:
            cid=opaque(key,'candidate',expected_plan_sha,role,x['index'],x['terminal_sha256'])
            require(cid not in mapping,'duplicate blind identity')
            candidates.append({'candidate_id':cid,'translation':x['prediction']})
            mapping[cid]={'group_id':group_id,'index':x['index'],'arm':x['arm'],'role':role,'direction':x['direction'],'request_sha256':x['request_sha256'],'terminal_sha256':x['terminal_sha256'],'prediction_sha256':x['prediction_sha256']}
        packet.append({'group_id':group_id,'direction':rs[0]['direction'],'source':items[0]['source'],'reference':items[0]['reference'],'candidates':sorted(candidates,key=lambda x:x['candidate_id'])})
    public={'schema':'l01-blind-semantic-packet/v1','role':role,'groups':sorted(packet,key=lambda x:x['group_id'])}
    private={'schema':'l01-private-blind-map/v1','role':role,'plan_sha256':expected_plan_sha,'packet_sha256':digest(public),'mapping':mapping}
    return public,private

def bind_judgments(packet,judgments):
    """Seal exact reviewer coverage only; no semantic severity/acceptance rule."""
    expected={c['candidate_id'] for g in packet['groups'] for c in g['candidates']}
    require(len(expected)==96,'packet coverage')
    seen={}
    for j in judgments:
        require(set(j)=={'candidate_id','judgment'},'judgment shape')
        i=j['candidate_id']
        require(i in expected and i not in seen,'unknown/duplicate judgment')
        require(isinstance(j['judgment'],dict) and bool(j['judgment']),'empty judgment')
        seen[i]=j['judgment']
    require(set(seen)==expected,'incomplete judgments')
    return {'schema':'l01-blind-judgment-coverage/v1','packet_sha256':digest(packet),'judgments_sha256':digest(seen),'count':len(seen),'status':'COVERAGE_ONLY_NOT_SEMANTIC_ACCEPTANCE'}


def reconcile_blind_review(plan_bytes,packet,private_map,judgments,coverage,key,*,
                           trusted_packet_sha, trusted_map_sha, trusted_coverage_sha,
                           expected_plan_sha=PLAN_SHA):
    """Pure reconciliation after independent judgments have been sealed.

    Trusted hashes must come from separately authenticated, pre-unblinding
    receipts, not from the supplied packet/map/coverage themselves. Caller
    owns provenance, reviewer identity, authorization and semantic decision.
    No output is written and no quality acceptance is computed here.
    """
    require(all(valid_sha(x) for x in (trusted_packet_sha,trusted_map_sha,trusted_coverage_sha)),'trusted receipt digests')
    require(digest(packet)==trusted_packet_sha and digest(private_map)==trusted_map_sha and digest(coverage)==trusted_coverage_sha,'receipt drift')
    require(hashlib.sha256(plan_bytes).hexdigest()==expected_plan_sha,'plan bytes')
    require(isinstance(key,bytes) and len(key)>=32,'private blinding key')
    role=packet['role']
    require(role in ('calibration','selection'),'role')
    require(packet['schema']=='l01-blind-semantic-packet/v1' and private_map['schema']=='l01-private-blind-map/v1','schema')
    require(private_map['role']==role and private_map['plan_sha256']==expected_plan_sha and private_map['packet_sha256']==trusted_packet_sha,'map scope')
    require(bind_judgments(packet,judgments)==coverage,'judgment seal drift')
    rows=json.loads(plan_bytes)['rows']
    require(len(rows)==192 and [r['index'] for r in rows]==list(range(1,193)),'plan shape')
    expected={r['index']:r for r in rows if r['role']==role}
    require(len(expected)==96,'role coverage')
    mapping=private_map['mapping']
    by_judgment={j['candidate_id']:j['judgment'] for j in judgments}
    require(set(mapping)==set(by_judgment),'mapping coverage')
    result=[];seen=set();group_ids=set()
    for g in packet['groups']:
        gid=g['group_id']
        require(gid not in group_ids and len(g['candidates'])==6,'group shape')
        group_ids.add(gid)
        arms=set();source_groups=set()
        for c in g['candidates']:
            cid=c['candidate_id']; m=mapping[cid]; i=m['index']
            require(i in expected and i not in seen,'index coverage')
            r=expected[i]
            require(all(m[k]==r[k] for k in ('role','direction','arm','request_sha256')),'frozen row binding')
            require(m['group_id']==gid==opaque(key,'group',expected_plan_sha,role,r['group']) and g['direction']==r['direction'],'group binding')
            require(valid_sha(m['terminal_sha256']) and valid_sha(m['prediction_sha256']),'prediction/terminal digest')
            require(cid==opaque(key,'candidate',expected_plan_sha,role,i,m['terminal_sha256']),'candidate binding')
            require(sha_text(c['translation'])==m['prediction_sha256'],'translation drift')
            seen.add(i);arms.add(m['arm']);source_groups.add(r['group'])
            result.append({'index':i,'role':role,'direction':r['direction'],'arm':r['arm'],
                           'request_sha256':r['request_sha256'],'terminal_sha256':m['terminal_sha256'],
                           'prediction_sha256':m['prediction_sha256'],'judgment':by_judgment[cid]})
        require(arms==set(ARMS) and len(source_groups)==1,'matched review coverage')
    require(len(group_ids)==16 and seen==set(expected),'complete role review')
    result.sort(key=lambda x:x['index'])
    return {'schema':'l01-reconciled-private-judgments/v1','role':role,'count':len(result),
            'packet_sha256':trusted_packet_sha,'map_sha256':trusted_map_sha,'coverage_sha256':trusted_coverage_sha,
            'records':result,'status':'IDENTITY_COVERAGE_ONLY_NOT_SEMANTIC_ACCEPTANCE'}
