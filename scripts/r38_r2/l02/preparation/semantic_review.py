"""Prepared L02 blind review bound to the sealed private evaluation ledger."""
import hashlib
import hmac
import json
from training_ledger import canonical, sha


def opaque(key, *parts):
    return hmac.new(key, canonical(list(parts)), hashlib.sha256).hexdigest()


def build(ledger, rows, sources, key, *, role, trusted_terminal, trusted_sources_sha):
    """Caller authenticates terminal/source pins and independent role release.

    This reads a complete private panel; never exports it or authorizes review.
    Sources are a separately pinned map of group ID to original source text.
    """
    if role not in ('calibration','selection') or not isinstance(key,bytes) or len(key)<32:
        raise ValueError('role or key')
    done,terminal=ledger.scan()
    if len(done)!=len(ledger.order) or terminal!=trusted_terminal:
        raise ValueError('terminal panel binding')
    if sha(canonical(sources))!=trusted_sources_sha or set(sources)!=set(ledger.plan['groups']):
        raise ValueError('source binding')
    groups={};mapping={}
    for index,((arm,group),receipt) in enumerate(zip(ledger.order,done),1):
        p=ledger.plan['groups'][group]
        if any(receipt.get(k)!=v for k,v in dict(index=index,arm=arm,group=group,role=p['role'],direction=p['direction']).items()):
            raise ValueError('receipt identity')
        if p['role']!=role:continue
        row=rows[group]
        if sha(canonical(row))!=p['row_sha256'] or not isinstance(sources[group],str) or not sources[group].strip():
            raise ValueError('row/source binding')
        raw=(ledger.root/f'{index:04d}'/'private.json').read_bytes()
        if sha(raw)!=receipt['private_sha256']:raise ValueError('prediction binding')
        pred=json.loads(raw)['text']
        if not isinstance(pred,str):raise ValueError('prediction type')
        gid=opaque(key,'group',ledger.identity,role,group)
        cid=opaque(key,'candidate',ledger.identity,role,index,receipt['private_sha256'])
        if cid in mapping:raise ValueError('duplicate identity')
        g=groups.setdefault(gid,dict(group_id=gid,direction=p['direction'],source=sources[group],reference=row['reference'],candidates=[]))
        g['candidates'].append(dict(candidate_id=cid,translation=pred))
        mapping[cid]=dict(index=index,arm=arm,group=group,role=role,direction=p['direction'],group_id=gid,private_sha256=receipt['private_sha256'])
    for g in groups.values():
        if len(g['candidates'])!=len(ledger.plan['arms']):raise ValueError('incomplete group')
        g['candidates'].sort(key=lambda x:x['candidate_id'])
    packet=dict(schema='l02-blind-packet/v1',role=role,groups=sorted(groups.values(),key=lambda x:x['group_id']))
    private=dict(schema='l02-blind-map/v1',plan_sha256=ledger.identity,terminal_sha256=terminal,packet_sha256=sha(canonical(packet)),mapping=mapping)
    return packet,private


def seal(packet, judgments):
    expected={c['candidate_id'] for g in packet['groups'] for c in g['candidates']}
    seen={}
    for j in judgments:
        if set(j)!={'candidate_id','judgment'} or j['candidate_id'] not in expected or j['candidate_id'] in seen or not isinstance(j['judgment'],dict) or not j['judgment']:
            raise ValueError('judgment identity or content')
        seen[j['candidate_id']]=j['judgment']
    if not expected or set(seen)!=expected:raise ValueError('incomplete judgments')
    return dict(packet_sha256=sha(canonical(packet)),judgments_sha256=sha(canonical(seen)),count=len(seen),status='COVERAGE_ONLY')


def reconcile(ledger, rows, sources, key, judgments, *, role, trusted_terminal, trusted_sources_sha, trusted_packet_sha, trusted_map_sha, trusted_coverage_sha):
    """Rebuild exact blind mapping, then verify independently sealed hashes."""
    packet,private=build(ledger,rows,sources,key,role=role,trusted_terminal=trusted_terminal,trusted_sources_sha=trusted_sources_sha)
    coverage=seal(packet,judgments)
    if (sha(canonical(packet)),sha(canonical(private)),sha(canonical(coverage)))!=(trusted_packet_sha,trusted_map_sha,trusted_coverage_sha):
        raise ValueError('independent receipt drift')
    records=[dict(**private['mapping'][j['candidate_id']],judgment=j['judgment']) for j in judgments]
    return dict(status='IDENTITY_COVERAGE_ONLY_NOT_SEMANTIC_ACCEPTANCE',role=role,records=sorted(records,key=lambda x:x['index']))
