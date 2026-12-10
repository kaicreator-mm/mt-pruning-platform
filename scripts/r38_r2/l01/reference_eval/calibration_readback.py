"""Read-only L01 calibration progress; no inference, selection scoring or gate changes."""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

PLAN_SHA = '47cdfb66298cccc9324e8c6f5db1b56c706730da4e9ff4652faf86a3bcaa203c'
METRIC_SHA = '730e75e91cf7bc3c2dfeb27fe8f93b3ab41ea980229b155310d898c9fe42f52f'
ARMS = ('L3_LOOP','L3_PAR','L15_18_LOOP','L15_18_PAR','L3_RESIDUAL','FUSION_OFF')
DIRECTIONS = ('my-zh','zh-my')
TEXT_PAIRS = (('L3_LOOP','L3_PAR'),('L15_18_LOOP','L15_18_PAR'),('L3_LOOP','FUSION_OFF'),('L15_18_LOOP','FUSION_OFF'),('L3_RESIDUAL','FUSION_OFF'))

def require(ok, why):
    if not ok:
        raise ValueError(why)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def plan_rows(plan):
    rows=plan['rows']
    require(len(rows)==192 and [r['index'] for r in rows]==list(range(1,193)), 'plan cardinality/order')
    grouped=defaultdict(list)
    for r in rows:
        require(r['role'] in ('calibration','selection') and r['direction'] in DIRECTIONS,'role/direction')
        grouped[r['group']].append(r)
    require(len(grouped)==32,'group count')
    for group in grouped.values():
        require(tuple(r['arm'] for r in group)==ARMS and len({(r['role'],r['direction']) for r in group})==1,'matched group integrity')
    require(Counter((r['role'],r['direction']) for r in rows)=={(role,d):48 for role in ('calibration','selection') for d in DIRECTIONS},'stratum counts')
    require([r['role'] for r in rows]==['calibration']*96+['selection']*96,'role isolation order')
    return rows

def report(rows, records):
    # Caller provides calibration records only. Partial groups are never pooled.
    cal={r['index']:r for r in rows if r['role']=='calibration'}
    seen={}
    for x in records:
        i=x['index']; require(i in cal and i not in seen,'unknown/duplicate/noncalibration result')
        r=cal[i]
        require(all(x[k]==r[k] for k in ('group','arm','direction','role')),'identity mismatch')
        require(x['stop'] in ('EOS','LENGTH') and x['semantic_guards']=='PENDING_INDEPENDENT_REFERENCE_REVIEW','unexpected terminal state')
        require(math.isfinite(x['chrf2pp']) and 0<=x['chrf2pp']<=100,'metric range')
        require(0<x['peak_reserved_mib']<=15000 and 0<x['max_lease_seconds']<=10800 and x['lease_seconds']>=x['max_lease_seconds'] and x['decisions']>0,'resource range')
        require(isinstance(x.get('prediction_sha256'),str) and len(x['prediction_sha256'])==64 and all(ch in '0123456789abcdef' for ch in x['prediction_sha256']),'prediction digest')
        seen[i]=x
    output={}
    for d in DIRECTIONS:
        groups=defaultdict(list)
        for r in cal.values():
            if r['direction']==d: groups[r['group']].append(r['index'])
        full=[[seen[i] for i in ids] for ids in groups.values() if all(i in seen for i in ids)]
        incomplete=[sum(i in seen for i in ids) for ids in groups.values() if any(i in seen for i in ids) and not all(i in seen for i in ids)]
        arms={}
        for a in ARMS:
            items=[next(x for x in g if x['arm']==a) for g in full]
            if items:
                arms[a]={'mean_sentence_chrfpp':mean(x['chrf2pp'] for x in items),
                         'mean_load_inclusive_seconds':mean(x['load_inclusive_seconds'] for x in items),
                         'peak_reserved_mib':max(x['peak_reserved_mib'] for x in items)}
        comparisons={}
        for loop,par in (('L3_LOOP','L3_PAR'),('L15_18_LOOP','L15_18_PAR')):
            deltas=[next(x['chrf2pp'] for x in g if x['arm']==loop)-next(x['chrf2pp'] for x in g if x['arm']==par) for g in full]
            if deltas:
                comparisons[loop]={'mean_paired_delta':mean(deltas),'wins':sum(x>0 for x in deltas),'ties':sum(x==0 for x in deltas),'losses':sum(x<0 for x in deltas)}
        equivalence={}
        for a,b in TEXT_PAIRS:
            matches=[next(x for x in g if x['arm']==a)['prediction_sha256']==next(x for x in g if x['arm']==b)['prediction_sha256'] for g in full]
            if matches:
                equivalence[a+'/'+b]={'identical':sum(matches),'changed':len(matches)-sum(matches),'matched_groups':len(matches)}
        diversity=Counter(len({x['prediction_sha256'] for x in g}) for g in full)
        output[d]={'complete_matched_groups':len(full),'planned_groups':8,'partial_group_result_counts':incomplete,'arms':arms,'paired':comparisons,
                   'decoded_text_equivalence':equivalence,'distinct_decoded_texts_per_group_histogram':dict(sorted(diversity.items()))}
    return {'status':'DESCRIPTIVE_CALIBRATION_ONLY_NO_SELECTION','sealed_calibration_requests':len(seen),'planned_calibration_requests':96,
            'semantic_quality':'PENDING_INDEPENDENT_REFERENCE_REVIEW','metric_aggregation':'arithmetic mean of sentence chrF++ (not corpus chrF++)','directions':output}

def collect(stage,ops,rows):
    # Read only the calibration prefix; even after selection is running,
    # do not open selection terminal/prediction files. Live writes are not used.
    roots=[('reference-formal-grouped-v1',range(1,12),7585731456),
           ('reference-formal-recovery-v2',range(12,20),7588164338),
           ('reference-formal-recovery-v3',range(20,97),7591505732)]
    records=[]
    for name, indices, authority in roots:
        control=ops/name
        if not control.exists():continue
        by_request=defaultdict(list)
        for folder in sorted(control.iterdir()):
            if not folder.is_dir() or not folder.name.isdecimal():continue
            att=folder/'attempt.json'; seal=folder/'seal.json'; ext=folder/'external.json'
            if not att.is_file():continue
            a=read(att)
            i=a['index']
            if i not in indices:continue  # skips original pre-model refusal and selection
            if not (seal.is_file() and ext.is_file()):continue
            z=read(seal);e=read(ext)
            require(z['index']==i and a['admission']==authority and a['slot']==int(folder.name),'attempt identity')
            require(e['seal_sha256']==canonical_hash(z) and isinstance(e['comment'],int) and e['comment']>0,'local external seal binding')
            require(z['metric_sha256']==METRIC_SHA and digest(att)==z['attempt_sha256'],'metric/attempt digest')
            require(digest(folder/'worker.json')==z['worker_sha256'] and digest(folder/'worker-attempt.json')==z['worker_attempt_sha256'],'worker digest')
            require(0<z['actual_lease_wall_ms']<=10800000 and 0<z['memory']['peak_reserved_mib']<=15000,'group resource limits')
            by_request[i].append(z)
            if z['terminal_sha256'] is None:continue
            term=stage/name/f'{i:03}'/'terminal.json'
            require(digest(term)==z['terminal_sha256'],'terminal digest')
            for filename,h in z['manifest']['files'].items():
                require(Path(filename).name==filename and digest(term.parent/'segments'/filename)==h,'segment digest')
            t=read(term);q=read(term.parent/'segments/request.json')['identity']
            r=rows[i-1]
            require(q['index']==i and all(q[k]==r[k] for k in ('group','arm','role','direction')),'plan binding')
            require(t['metric_sha256']==METRIC_SHA and t['stop']==z['manifest']['stop'],'terminal metric/stop')
            require(hashlib.sha256(t['prediction'].encode('utf-8')).hexdigest()==t['prediction_sha256'],'decoded prediction digest')
            # Earlier continuation groups can have distinct leases. Sum only
            # immutable sealed groups belonging to the same request.
            groups=by_request[i]
            require([g['group_index'] for g in groups]==list(range(len(groups))) and groups[-1]==z,'group order')
            records.append(dict(index=i,group=r['group'],arm=r['arm'],role=r['role'],direction=r['direction'],
                chrf2pp=t['chrf2pp'],stop=t['stop'],semantic_guards=t['semantic_guards'],prediction_sha256=t['prediction_sha256'],
                peak_reserved_mib=max(g['memory']['peak_reserved_mib'] for g in groups),
                lease_seconds=sum(g['actual_lease_wall_ms'] for g in groups)/1000,
                max_lease_seconds=max(g['actual_lease_wall_ms'] for g in groups)/1000,
                load_inclusive_seconds=sum(g['load_inclusive_seconds'] for g in groups),
                decisions=sum(g['actual_decisions'] for g in groups)))
    return records

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--ops',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args();require(digest(a.plan)==PLAN_SHA,'frozen plan digest')
    rows=plan_rows(read(a.plan));print(json.dumps(report(rows,collect(a.stage,a.ops,rows)),sort_keys=True,indent=2))

if __name__=='__main__':main()
