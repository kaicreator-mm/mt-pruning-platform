"""Fit-only evidence comparison. No policy fitting, model, or evaluation."""
import json,hashlib,statistics as st
from pathlib import Path
PINS={
'docs/research/r38-r2/m01/fit38-router-input.json':'f2bf845b796037d14b08bf3c546e3a9fff06d9fa0bd1ec8e9dc11c364d9d7e47',
'docs/research/r38-r1/d01/replay-result.json':'caa62d70a407ebd7c587fe5ca70ca19eaa474a80725853c007e71569da0d28e8',
'docs/research/r38-r2/a01/final-fit110-layer-map.json':'df2e65095569f82a8949cc89aa017f9cf3bf1e3fde9a8f59238ade12f51533d7'}
MARGINS=('student_margin4_5','student_margin6_7','student_margin8_9')
def rank(xs):
    a=sorted(enumerate(xs),key=lambda t:t[1]);out=[0.0]*len(xs);i=0
    while i<len(a):
        j=i+1
        while j<len(a) and a[j][1]==a[i][1]:j+=1
        for k in range(i,j):out[a[k][0]]=(i+j-1)/2
        i=j
    return out
def rho(x,y):
    a,b=rank(x),rank(y)
    return st.correlation(a,b) if len(set(a))>1 and len(set(b))>1 else None
def run(root):
    def get(p):
        b=(root/p).read_bytes();assert hashlib.sha256(b).hexdigest()==PINS[p],p;return json.loads(b)
    fit,d01,full=[get(p) for p in PINS]
    assert fit['positions']==2371 and fit['route_layer_positions']==111437 and len(fit['cells'])==1504
    assert full['group_count']==110 and full['positions']==8818
    layers={x['layer']:x for x in full['layers'] if x['geometry']=='moe'};assert set(layers)==set(range(1,48))
    cells={(x['direction'],x['target_kind'],x['phase'],x['outcome'],x['layer']):x for x in fit['cells']};assert len(cells)==len(fit['cells'])
    strata=[]
    for d in ('my-zh','zh-my'):
        for t in ('ALT_HUMAN_REFERENCE','LOCAL_K128_ALT_DISTILLATION'):
            for ph in ('prefill','decode'):
                a=[cells[d,t,ph,'all',l] for l in range(1,48)]
                ov=[layers[l]['metrics'][d+'/'+ph]['current_mapped_top8_overlap'] for l in range(1,48)]
                assert all(layers[l]['metrics'][d+'/'+ph]['current_groups']==55 for l in range(1,48))
                contrasts=[]
                for m in MARGINS:
                    pairs=[]
                    for l in range(1,48):
                        x=cells.get((d,t,ph,'teacher_only',l));y=cells.get((d,t,ph,'both_match',l))
                        if x and y:pairs.append((x[m]-y[m],x['groups'],y['groups']))
                    contrasts.append(dict(margin=m,paired_layer_cells=len(pairs),teacher_only_group_count_range=[min(v[1] for v in pairs),max(v[1] for v in pairs)] if pairs else None,both_match_group_count_range=[min(v[2] for v in pairs),max(v[2] for v in pairs)] if pairs else None,mean_difference=st.mean(v[0] for v in pairs) if pairs else None,positive_cells=sum(v[0]>0 for v in pairs),negative_cells=sum(v[0]<0 for v in pairs),zero_cells=sum(v[0]==0 for v in pairs)))
                strata.append(dict(direction=d,target_kind=t,phase=ph,full_cohort_groups=55,fit38_group_count_range=[min(x['groups'] for x in a),max(x['groups'] for x in a)],layer_count=47,mean_margins={m:st.mean(x[m] for x in a) for m in MARGINS},layer_rank_correlation_margin_to_full_overlap={m:rho([x[m] for x in a],ov) for m in MARGINS},conditional_contrast=contrasts))
    # Preserve historical actual same-state gate; no new K4/6 execution.
    assert d01['source_groups']==16 and len(d01['rows'])==48
    hist=[]
    for d in ('my-zh','zh-my'):
        rows=[x for x in d01['rows'] if x['direction']==d]
        assert len(rows)==24 and len({x['group_sha256'] for x in rows})==8
        for k in ('4','6'):
            err=[x['relative_output_norm_error'][k] for x in rows]
            hist.append(dict(direction=d,topk=int(k),positions=len(err),mean_error=st.mean(err),min_error=min(err),pass_count=sum(v<=0.05 for v in err),threshold_inherited=0.05,omitted_mass_mean=st.mean(x['omitted_mass'][k] for x in rows)))
    assert all(x['pass_count']==0 for x in hist)
    return dict(status='ACTUAL_ROUTING_EVIDENCE_ANALYSIS_NO_DISTINCT_POLICY_SIGNAL_YET',input_pins=PINS,fit38_positions=2371,full_fit_groups=110,full_fit_positions=8818,moe_layer_direction_phase_cells=188,strata=strata,historical_actual_topk_negative=hist,policy_candidates_executed=0,optimizer_steps=0,new_generation_requests=0,model_execution='NOT_RUN',gpu_minutes=0,disposition='HOLD_NO_NEW_POLICY_WITHOUT_QUALIFIED_CAUSAL_CONDITION',default='Top8_single_visit',limits='Layer rank associations are descriptive on overlapping unequal cohorts; conditional group coverage differs, not paired position-level causal evidence. Diagnostic OFF differs from native OFF; score gaps not calibrated confidence. Historical L18 negative remains bounded. No current qualified memory or recurrence signal, no equal-compute policy replay, no inference of quality or actual reduced calls.')
if __name__=='__main__':print(json.dumps(run(Path.cwd()),indent=2,sort_keys=True,allow_nan=False))
