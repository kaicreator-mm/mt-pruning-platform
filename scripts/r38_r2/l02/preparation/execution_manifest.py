"""Compile a future L02 matched execution manifest, never authorize dispatch."""
from training_ledger import canonical, sha
from segment_train import pinned_rows


def compile_manifest(receipt, receipt_sha, plan, fit, schedules, evaluation):
    if sha(canonical(receipt)) != receipt_sha or receipt.get('disposition') != 'POSITIVE_L01' or receipt.get('requests_reconciled') != 192 or receipt.get('semantic_review') != 'PASS' or receipt.get('both_directions') is not True:
        raise ValueError('authenticated positive predecessor required')
    base=receipt['baseline']; window=tuple(base['window'])
    if base['arm'] not in ('L3_LOOP','L15_18_LOOP') or window != ((3,3) if base['arm']=='L3_LOOP' else (15,18)) or (base['rank'],base['visits'])!=(4,2):
        raise ValueError('predecessor shape')
    if plan.get('receipt_sha256')!=receipt_sha or plan.get('checkpoint_sha256')!=base['checkpoint_sha256'] or tuple(plan['window'])!=window:
        raise ValueError('predecessor binding')
    if sha(canonical(fit))!=base['fit_sha256'] or sha(canonical(evaluation))!=base['eval_sha256'] or sha(canonical(schedules))!=plan['schedule_sha256']:
        raise ValueError('input bundle binding')
    if not schedules or not evaluation or set(fit)&set(evaluation):raise ValueError('role isolation')
    for s in schedules:pinned_rows(s,fit)
    groups={}
    for g,r in evaluation.items():
        if set(r)!={'group','role','direction','ids','reference'} or r['group']!=g or r['role'] not in ('calibration','selection') or r['direction'] not in ('zh-my','my-zh') or not r['ids'] or any(type(t) is not int or t<0 or t>=120832 for t in r['ids']) or not isinstance(r['reference'],str) or not r['reference'].strip():
            raise ValueError('evaluation row')
        groups[g]={k:r[k] for k in ('role','direction')};groups[g]['row_sha256']=sha(canonical(r))
    for role in ('calibration','selection'):
        counts=[sum(r['role']==role and r['direction']==d for r in groups.values()) for d in ('zh-my','my-zh')]
        if not counts[0] or counts[0]!=counts[1]:raise ValueError('balanced role panel')
    candidates=plan['candidates']
    if not 1<=len(candidates)<=3:raise ValueError('candidate count')
    arms={};pairs=[];seen=set()
    for i,c in enumerate(candidates,1):
        if set(c)!={'axis','rank','visits'} or type(c['rank']) is not int or type(c['visits']) is not int or c['rank'] not in (4,16,32,64) or c['visits'] not in (2,3,4):raise ValueError('candidate shape')
        axis=c['axis'];rank=c['rank'];visits=c['visits']
        if axis not in ('rank','depth','state') or (rank!=4)!=(axis=='rank') or (visits!=2)!=(axis=='depth'):raise ValueError('single axis')
        k=(axis,rank,visits)
        if k in seen:raise ValueError('duplicate candidate')
        seen.add(k);a=f'p{i}-control';b=f'p{i}-candidate'
        arms[a]=dict(axis='control',rank=4,visits=2);arms[b]=dict(c);pairs.append(dict(control=a,candidate=b))
    totals=dict(arms=len(arms),updates=len(arms)*len(schedules),requests=len(arms)*len(groups))
    if totals['updates']>1800 or totals['requests']>768:raise ValueError('global budget')
    return dict(status='PREPARATION_ONLY_NOT_AUTHORIZED',receipt_sha256=receipt_sha,plan_sha256=sha(canonical(plan)),checkpoint_sha256=base['checkpoint_sha256'],window=list(window),arms=arms,pairs=pairs,schedule=[sha(canonical(s)) for s in schedules],fit_groups=sorted(fit),groups=groups,totals=totals)


def bind_eval(manifest, training):
    """Bind complete arm ledgers; caller must authenticate manifest and terminals."""
    if set(training)!=set(manifest['arms']):raise ValueError('training arm coverage')
    arms={}
    for arm,l in training.items():
        done,_=l.scan()
        if tuple(l.schedule)!=tuple(manifest['schedule']) or len(done)!=len(l.schedule) or not done:raise ValueError('incomplete training or schedule drift')
        expected={'manifest_sha256':sha(canonical(manifest)),'arm':arm}
        if l.header!=canonical({'schema':'l02-training-ledger/v1','binding':expected,'schedule':l.schedule}):raise ValueError('training identity')
        arms[arm]={'ledger_identity':l.identity,'checkpoint_sha256':done[-1]['checkpoint_sha256']}
    return dict(arms=arms,groups=manifest['groups'],fit_groups=manifest['fit_groups'])
