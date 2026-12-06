"""I36 conditional native/dev comparison; reuse exact Fusion baseline and paired evidence loader."""
import importlib.util,json,pathlib as P,sys,math
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=D/'i36-prospective-recovery-v1'
NATIVE=R/'r31-k64-small-v1/flores-zhmy200.json'
DEV=D/'i01-source-target-v1/development.json'
NATIVE_SHA='2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63'
DEV_SHA='5faf17bf38f996faf2a3fd4572ed9ea6d8a056373f497cc338018b4749deaf1e'
DIRS=('zh-my','my-zh')
GATES={'zh-my':39.069,'my-zh':21.135}
BASE={'native':{'zh-my':37.110449,'my-zh':19.432519},'dev':{'zh-my':40.124077,'my-zh':41.511501}}
A=D/'i36_paired_analysis.py'
A_SHA='4542748abfbf7d91bfc7f631dbb43dada24b700a7896840bf87cd6650b6ea888'

def choose(screen):
    """Do not accept a role-only gain, missing evidence, or an inconsistent summary."""
    assert set(screen)=={'ce','contrast'}
    out=[]
    for arm in ('ce','contrast'):
        v=screen[arm]
        allowed=bool(v['held_full_fact_recovery']) and bool(v['fact_protection']) and not v['fact_regression_or_hold'] and not v['role_regression_or_hold']
        assert type(v['advance_broad_eval']) is bool and v['advance_broad_eval']==allowed
        if allowed:out.append(arm)
    return out

def quality_gate(scores, lengths, baseline_lengths):
    assert set(scores)==set(lengths)==set(baseline_lengths)==set(DIRS)
    assert all(math.isfinite(v) and 0<=v<=100 for v in scores.values())
    return all(scores[d]>=GATES[d] and lengths[d]<=baseline_lengths[d] for d in DIRS)

def module():
    import hashlib
    assert hashlib.sha256(A.read_bytes()).hexdigest()==A_SHA
    spec=importlib.util.spec_from_file_location('i36_paired_analysis',A)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def admission(m,verdict):
    evidence=m.read(W/'paired-evidence.json');v=m.read(verdict);s=m.read(W/'semantic-screen.json')
    assert evidence['status']=='ACTUAL_PAIRED_EVIDENCE_REQUIRES_SOURCE_REVIEW' and len(evidence['rows'])==64
    assert s['status']=='SCOPED_BUILDER_SCREEN_NOT_RELEASE'
    assert s['evidence_sha256']==v['evidence_sha256']==m.sha(W/'paired-evidence.json') and s['verdict_sha256']==m.sha(verdict)
    for n,h in evidence['files'].items():assert m.sha(R/n)==h,str(n)
    fresh=m.screen(evidence['rows'],v['verdicts']);assert fresh==s['result']
    arms=choose(fresh);models={}
    for name in arms:
        p=W/name/'export-result.json';r=m.read(p)
        assert r['status']=='ACTUAL_I36_MATCHED_ARM_EXPORT' and r['arm']==name and r['anchor_sha256']==m.ANCHOR
        assert r['targets']==336 and r['untouched']==430 and r['changed_elements']>0 and r['output_sha256']==evidence['models'][name]
        assert m.sha(W/name/'k64-q4mp.gguf')==r['output_sha256']
        models[name]=dict(model_sha256=r['output_sha256'],export_result_sha256=m.sha(p))
    return dict(status='I36_BROAD_SCOPE_ADMISSION_NOT_RELEASE',arms=arms,models=models,evidence_sha256=m.sha(W/'paired-evidence.json'),screen_sha256=m.sha(W/'semantic-screen.json'),verdict_sha256=m.sha(verdict),native_sha256=m.sha(NATIVE),dev_sha256=m.sha(DEV),limits='Only held-screen-positive arms. No qualification or promotion; native200 exposed development. Source-level semantic review remains mandatory.')

def prepare(m,verdict):
    a=admission(m,verdict);assert a['native_sha256']==NATIVE_SHA and a['dev_sha256']==DEV_SHA
    m.dump(W/'broad-admission.json',a)
    print(' '.join(a['arms']))

def analyze(m,verdict):
    import numpy as np
    from sacrebleu.metrics import CHRF
    a=m.read(W/'broad-admission.json');assert a==admission(m,verdict) and a['arms']
    files={};summaries={};details={};metric=CHRF(word_order=2)
    for key,path,h,n,base_run in (
        ('native',NATIVE,NATIVE_SHA,200,'r32-anchor-fusion-native200-v1'),
        ('dev',DEV,DEV_SHA,16,'r32-i06-dev16-v1')):
        rows=m.read(path,h)['rows'];assert len(rows)==n and len({r['id'] for r in rows})==n
        arms={'fusion':m.load_arm(R/base_run,'fusion',rows,m.ANCHOR,files)}
        for name in a['arms']:
            arms[name]=m.load_arm(R/('r32-i36-'+key+'-eval-v1'),name,rows,a['models'][name]['model_sha256'],files)
        detail=[];summary={}
        for row in rows:
            i=row['id'];rs={name:z[i] for name,z in arms.items()};req=[v[1] for v in rs.values()];assert all(x==req[0] for x in req)
            detail.append(dict(id=i,direction=row['direction'],source=row['source'],reference=row['reference'],arms={name:dict(text=v[0]['text'],finish=v[0]['finish'],score=metric.sentence_score(v[0]['text'],[row['reference']]).score) for name,v in rs.items()}))
        for direction in DIRS:
            v=[r for r in detail if r['direction']==direction];assert len(v)==n//2
            ref=[r['reference'] for r in v]
            z={name:dict(corpus_chrf_pp=metric.corpus_score([r['arms'][name]['text'] for r in v],[ref]).score,length_finish=sum(r['arms'][name]['finish']=='length' for r in v),non_eos=sum(r['arms'][name]['finish']!='eos' for r in v)) for name in arms}
            assert abs(z['fusion']['corpus_chrf_pp']-BASE[key][direction])<1e-5
            comparisons={}
            for name in a['arms']:
                delta=np.array([r['arms'][name]['score']-r['arms']['fusion']['score'] for r in v])
                ix=np.random.default_rng(127).integers(0,len(v),(10000,len(v)))
                comparisons[name]=dict(mean_sentence_delta=float(delta.mean()),paired_sentence_bootstrap_ci95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),worst_ids=[v[i]['id'] for i in sorted(range(len(v)),key=lambda i:(delta[i],v[i]['id']))[:5]],new_non_eos_ids=[r['id'] for r in v if r['arms']['fusion']['finish']=='eos' and r['arms'][name]['finish']!='eos'])
            summary[direction]=dict(rows=len(v),arms=z,comparisons=comparisons)
        summaries[key]=summary;details[key]=detail
    gates={}
    for name in a['arms']:
        s=summaries['native'];scores={d:s[d]['arms'][name]['corpus_chrf_pp'] for d in DIRS};lens={d:s[d]['arms'][name]['length_finish'] for d in DIRS};base={d:s[d]['arms']['fusion']['length_finish'] for d in DIRS}
        gates[name]=dict(numeric_gate=quality_gate(scores,lens,base),new_non_eos_ids=[i for key in summaries for d in DIRS for i in summaries[key][d]['comparisons'][name]['new_non_eos_ids']],source_fact_review_required=True,promoted=False)
    out=dict(status='ACTUAL_I36_BROAD_STATISTICS_NOT_SEMANTIC_QUALIFICATION',admission_sha256=m.sha(W/'broad-admission.json'),summary=summaries,rows=details,gates=gates,verified_raw_sha256=files,limits='Sentence paired bootstrap is not corpus CI. Both native thresholds mandatory. Review all changed outputs for new severe semantic regressions; no automatic I07 admission, no independent qualification.')
    p=W/'broad-result.json';m.dump(p,out);print('RESULT',m.sha(p),json.dumps(gates),json.dumps(summaries))

if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[1] in ('prepare','analyze')
    m=module();{'prepare':prepare,'analyze':analyze}[sys.argv[1]](m,P.Path(sys.argv[2]))
