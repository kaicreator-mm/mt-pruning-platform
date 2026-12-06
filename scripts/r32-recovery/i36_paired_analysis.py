"""I36 actual paired evidence and bounded semantic screening. No auto gold labels."""
import collections, hashlib, json, pathlib as P, sys

R = P.Path.home()/'.cache/mt-pruning'
D = R/'r32-capability-recovery-v2'
W = D/'i36-prospective-recovery-v1'
ANCHOR = 'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
ARMS = ('fusion','ce','contrast')
# Frozen I25 local-fact controls; scope is the specified fact, not whole translation.
PROTECTED = {
    'gemini-scale01-my-zh-000021':'明天做饭前换煤气',
    'gemini-scale01-my-zh-000029':'三天内换新',
    'gemini-scale01-my-zh-000291':'周一入职、提前通知、第一周',
    'gemini-scale01-my-zh-000753':'62500缅元',
    'gemini-scale01-my-zh-001547':'明天改中午',
    'gemini-scale01-my-zh-001634':'银行职员通过邮件发送',
    'gemini-scale01-zh-my-000131':'明天结束',
    'gemini-scale01-zh-my-000756':'退货质检尚未完成',
    'gemini-scale01-zh-my-001378':'已收件且误送同名楼',
}


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()


def read(p, h=None):
    if h is not None: assert sha(p)==h, str(p)
    return json.loads(p.read_bytes())


def lines(p): return [json.loads(x) for x in p.read_text().splitlines()]


def dump(p, value):
    with p.open('x') as f: json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False)


def verify_record(base, row, rec, model, files, root):
    assert rec['id']==row['id'] and rec['direction']==row['direction'] and rec['model_sha256']==model
    q=base/rec['request_directory']
    for n,k in (('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')):
        p=q/n; assert sha(p)==rec[k],str(p); files[str(p.relative_to(root))]=rec[k]
    a=read(q/'request.json'); b=read(q/'response.json')
    assert a['prompt']==row['prompt_ids'] and a['temperature']==0 and a['top_k']==1
    assert b['tokens']==rec['raw_tokens'] and b['content']==rec['text']
    return rec,a


def load_arm(run, name, rows, model, files, root=R):
    done=read(run/'complete.json'); res=read(run/'result.json',done['result_sha256']); metric=res['metrics'][name]
    assert res['rows']==len(rows) and metric['model_sha256']==model
    base=run/name; journal=base/'runs.jsonl'; assert sha(journal)==metric['journal_sha256']
    by={x['id']:x for x in rows}; assert len(by)==len(rows)
    seen={}; repeats=collections.Counter(); allrows=lines(journal)
    dirs={x['direction'] for x in rows}
    assert len(allrows)==len(rows)+len(dirs)
    for rec in allrows:
        i=rec['id']; v=verify_record(base,by[i],rec,model,files,root)
        if rec['repeat']:
            old,req=seen[i]; assert (rec['text'],rec['raw_tokens'],rec['finish'],v[1])==(old['text'],old['raw_tokens'],old['finish'],req)
            repeats[rec['direction']]+=1
        else: assert i not in seen; seen[i]=v
    assert set(seen)==set(by) and repeats==collections.Counter(dirs)
    return seen


def historical(rows, files):
    old=D/'i25-matched-first-v1/evaluation'
    data=read(old/'targeted-fusion-baseline.json','de09bd177cfbddd538db29a0f00b2d8979baeb967b1067d4884ab68f7aa9d045')
    assert data['panel_sha256']==sha(old/'targeted-panel.json')
    for n,h in data['files'].items(): assert sha(R/n)==h; files[n]=h
    saved={x['id']:x for x in data['rows']}; assert len(saved)==len(rows)
    out={}
    for row in rows:
        i=row['id']; base=R/('r32-p0-risk-source-fusion-v1' if row['split']=='held_recovery' else 'r32-i25-source-screen-v1')/'fusion'
        recs=[x for x in lines(base/'runs.jsonl') if x['id']==i and not x['repeat']]; assert len(recs)==1
        rec=recs[0]; v=saved[i]
        assert all(rec[k]==v[k] for k in ('text','raw_tokens','response_sha256'))
        out[i]=verify_record(base,row,rec,ANCHOR,files,R)
    return out


def assemble(rows, arms, roles):
    out=[]
    for row in rows:
        i=row['id']; entries={a:arms[a][i] for a in ARMS}
        req=[v[1] for v in entries.values()]; assert all(q==req[0] for q in req)
        v={k:row[k] for k in ('id','source','direction','reference','split')}
        v.update(roles.get(i,{})); v['arms']={a:dict(text=x[0]['text'],finish=x[0]['finish'],response_sha256=x[0]['response_sha256']) for a,x in entries.items()}
        out.append(v)
    return out


def screen(rows, verdicts):
    """Explicit builder labels only. Fit/replay never give transfer credit."""
    by={r['id']:r for r in rows}; assert len(by)==len(rows) and set(verdicts)==set(by)
    for i,r in by.items():
        v=verdicts[i]; assert set(v)==set(ARMS)
        for a in ARMS:
            q=v[a]; assert q['facts'] in ('PASS','FAIL','HOLD') and q['note'].strip()
            assert q['role'] in (('PASS','FAIL','HOLD') if 'role' in r else ('NA',))
            if r['arms'][a]['finish']!='eos': assert q['facts']!='PASS' and q['role']!='PASS'
        if i in PROTECTED: assert r['split']=='historical_held_retention' and v['fusion']['facts']=='PASS'
    assert set(PROTECTED)<=set(by)
    groups=collections.defaultdict(list)
    for r in rows:
        if r['split']=='hold' and 'role' in r: groups[r['base_id']].append(r['id'])
    assert groups and all(len(v)==2 and {by[i]['role'] for i in v}=={'request','future'} for v in groups.values())
    def pair_ok(ids,a):return all(verdicts[i][a]['role']=='PASS' for i in ids)
    def facts_ok(ids,a):return all(verdicts[i][a]['facts']=='PASS' for i in ids)
    result={}
    for a in ('ce','contrast'):
        # Prior historical controls are out-of-fit for I36 but exposed in earlier research.
        protection=[r['id'] for r in rows if r['split'] not in ('fit','replay') and verdicts[r['id']]['fusion']['facts']=='PASS']
        role_protection=[r['id'] for r in rows if r['split']=='hold' and verdicts[r['id']]['fusion']['role']=='PASS']
        regress=[i for i in protection if verdicts[i][a]['facts']!='PASS']
        role_regress=[i for i in role_protection if verdicts[i][a]['role']!='PASS']
        recovered=[k for k,ids in groups.items() if not pair_ok(ids,'fusion') and pair_ok(ids,a)]
        strict=[k for k in recovered if facts_ok(groups[k],a)]
        result[a]=dict(held_pair_pass=sum(pair_ok(ids,a) for ids in groups.values()),held_pair_recovery=recovered,held_full_fact_recovery=strict,fact_protection=protection,fact_regression_or_hold=regress,role_regression_or_hold=role_regress,advance_broad_eval=bool(strict) and not regress and not role_regress and bool(protection))
    result['contrast']['incremental_strict_vs_ce']=[k for k in result['contrast']['held_full_fact_recovery'] if not (pair_ok(groups[k],'ce') and facts_ok(groups[k],'ce'))]
    return result


def main():
    train=read(W/'train.json','1f5103269f00306a08986612c5b6b6ac61222d2234566d12105809bbe30e6864')
    roles={v['id']:dict(base_id=p['id'],role=v['role']) for p in train['fit']+train['hold'] for v in p['variants']}
    assert len(roles)==26
    old=D/'i25-matched-first-v1/evaluation'; files={}; output=[]
    models={a:read(W/a/'export-result.json')['output_sha256'] for a in ('ce','contrast')}
    for key, path,h,n in (('prospective',W/'panel.json','631a25e4d0631235c635333c99738e878f46c1dc2a72f35f027293869970632f',44),('historical',old/'targeted-panel.json','07df31129aca6ae88dcc90c644ee36334cc28f6da542d49f1d6697ca335cdb45',20)):
        rows=read(path,h)['rows']; assert len(rows)==n
        a=load_arm(R/'r32-i36-prospective-baseline-v1','fusion',rows,ANCHOR,files) if key=='prospective' else historical(rows,files)
        arms={'fusion':a}
        for name,model in models.items(): arms[name]=load_arm(R/('r32-i36-'+key+'-eval-v1'),name,rows,model,files)
        detail=assemble(rows,arms,roles if key=='prospective' else {})
        if key=='historical':
            for r in detail: r['split']='historical_'+r['split']
        output+=detail
    assert len(output)==64 and len({r['id'] for r in output})==64
    assert set(PROTECTED)=={r['id'] for r in output if r['split']=='historical_held_retention'}
    for r in output:
        if r['id'] in PROTECTED:r['fact_contract']=PROTECTED[r['id']]
        else:r['fact_contract']='Source-grounded salient non-role facts; HOLD uncertainty.'
    result=dict(status='ACTUAL_PAIRED_EVIDENCE_REQUIRES_SOURCE_REVIEW',rows=output,files=files,models=models,limits='Historically trained and selected panels. Fit and replay are not transfer evidence. Explicit source-grounded role and fact labels required; no automatic quality or promotion.')
    p=W/'paired-evidence.json';dump(p,result);print('PAIRED_EVIDENCE',sha(p),len(output),len(files))
    for r in output:print(json.dumps(r,ensure_ascii=False))


if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:
        assert len(sys.argv)==3 and sys.argv[1]=='screen'
        evidence=read(W/'paired-evidence.json'); v=read(P.Path(sys.argv[2])); assert v['evidence_sha256']==sha(W/'paired-evidence.json')
        result=screen(evidence['rows'],v['verdicts']); dump(W/'semantic-screen.json',dict(status='SCOPED_BUILDER_SCREEN_NOT_RELEASE',evidence_sha256=v['evidence_sha256'],verdict_sha256=sha(P.Path(sys.argv[2])),result=result));print(json.dumps(result,ensure_ascii=False))
