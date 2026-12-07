"""R34 B01-B03 read-only reaggregation of existing actual evidence. No inference or training."""
import collections as C, hashlib, json, math, pathlib as P, statistics as S
R=P.Path.home()/'.cache/mt-pruning'
D=R/'r32-capability-recovery-v2'
W=R/'r33-evidence-v1'
pins={}
def load(p):
    b=p.read_bytes();pins[str(p.relative_to(R))]=hashlib.sha256(b).hexdigest()
    return json.loads(b)
def avg(a):return S.mean(a)
def corr(a,b):
    assert len(a)==len(b)>1
    aa=avg(a);bb=avg(b)
    return sum((x-aa)*(y-bb) for x,y in zip(a,b))/math.sqrt(sum((x-aa)**2 for x in a)*sum((y-bb)**2 for y in b))
def band(l):return 'L00' if l==0 else 'L01-15' if l<=15 else 'L16-31' if l<=31 else 'L32-47'
def main():
    whole=load(D/'whole-model-wave-v1/result.json')
    rows=load(D/'whole-model-wave-v1/layers.json')
    assert len(rows)==29184 and pins['r32-capability-recovery-v2/whole-model-wave-v1/layers.json']==whole['layers_sha256']
    # Equal source weighting, then equal layer weighting in each band; no cross-direction hidden metric equivalence claim.
    groups=C.defaultdict(list)
    for x in rows:
        k=(x['direction'],x['phase'],x['model'],x['id'],x['layer'])
        groups[k].append(x['l_out_teacher_rel'])
    src=C.defaultdict(list)
    for (d,p,m,i,l),vals in groups.items():src[d,p,m,i,band(l)].append(avg(vals))
    agg=C.defaultdict(list)
    for (d,p,m,i,b),v in src.items():agg[d,p,m,b].append(avg(v))
    bands={}
    for d in ('zh-my','my-zh'):
      for p in ('prefill','decode'):
        for b in ('L00','L01-15','L16-31','L32-47'):
          key=f'{d}/{p}/{b}'
          assert all(len(agg[d,p,m,b])==6 for m in ('base','fusion','s214','s250'))
          bands[key]={m:round(avg(agg[d,p,m,b]),6) for m in ('base','fusion','s214','s250')}
    i21=load(D/'i21-trajectory-bridge-v1/result.json')
    valid=[x for x in i21['rows'] if x['witness_gate']]
    assert len(valid)==i21['witness_count']==5
    propagation=[]
    for x in valid:
        ls=x['layers'];assert [y['layer'] for y in ls]==list(range(48))
        diffs=[y['layer'] for y in ls if y['distances']['l_out']['three_to_fusion']>0]
        last=ls[-1]['distances']['l_out']
        propagation.append({'id':x['id'],'first_changed':min(diffs),'unchanged_weight_moe_changed':sum(y['layer'] not in (11,32,41) and y['layer']>11 and y['distances'].get('ffn_moe_out',{}).get('three_to_fusion',0)>0 for y in ls),'final_hidden_improved':last['three_to_teacher']<last['fusion_to_teacher'],'kl_improved':x['teacher_kl']['three']<x['teacher_kl']['fusion'],'margin_distance_improved':abs(x['margins']['three']-x['margins']['teacher'])<abs(x['margins']['fusion']-x['margins']['teacher'])})
    fac=load(D/'component-intervention-v1/factorial-native-result.json')
    tr=load(D/'component-intervention-v1/factorial-trace-result.json')
    assert fac['request_objects_equal']==202
    factorial={}
    for d in ('zh-my','my-zh'):
        f=fac['directions'][d];c=f['corpus']
        factorial[d]={'corpus':c,'A_alone':c['A']-c['0'],'F_alone':c['F']-c['0'],'AF_total':c['AF']-c['0'],'corpus_interaction':c['AF']-c['A']-c['F']+c['0'],'effects':f['effects'],'trace':{p:tr['groups'][d+'/'+p] for p in ('prefill','decode')}}
    i40=load(D/'i40-source-form-components-v1/result.json')
    assert i40['reconstruction_gate'] and len(i40['rows'])==32
    oracle=C.defaultdict(list)
    for x in i40['rows']:
        k=(x['direction'],x['id'],x['layer'])
        oracle[k].append(x)
    comps={}
    for l in (3,15,30,33):
        q=[v for (d,i,ll),v in oracle.items() if ll==l]
        assert len(q)==4
        comps[str(l)]={'sources':len(q),'mean_error':avg([avg([x['error'] for x in v]) for v in q]),'source_balanced_oracle_remaining':{k:avg([avg([x['oracle_remaining_ratio'][k] for x in v]) for v in q]) for k in q[0][0]['oracle_remaining_ratio']}}
    routes=load(W/'wave02/b02.json');adj=load(W/'wave02/b03.json')
    assert len(routes['route_experts'])==3008 and routes['component_directions']=={'zh-my':82}
    layers=C.defaultdict(list)
    for x in routes['route_experts']:layers[x['layer']].append(x)
    assert set(layers)==set(range(1,48)) and all(len(v)==64 for v in layers.values())
    # Descriptive stability of source-balanced directional mass contrast and phase contrast.
    # Not expert knowledge labels, not a new selection/mask.
    stats={}
    for phase in ('prefill_last','forced_decode'):
        out=[]
        for l,v in sorted(layers.items()):
            def mass(x,split,d):return x['stats'][f'{split}/{d}/{phase}']['mean_mass']
            a=[mass(x,'train','zh-my')-mass(x,'train','my-zh') for x in v]
            b=[mass(x,'dev','zh-my')-mass(x,'dev','my-zh') for x in v]
            top=lambda z:set(sorted(range(64),key=lambda i:(-abs(z[i]),v[i]['expert']))[:8])
            t=top(a);u=top(b)
            out.append({'layer':l,'contrast_pearson':corr(a,b),'top8_abs_overlap':len(t&u),'top8_train_sign_agreement':sum(a[i]*b[i]>0 for i in t)})
        stats[phase]={'layers':out,'median_pearson':S.median(x['contrast_pearson'] for x in out),'median_top8_overlap':S.median(x['top8_abs_overlap'] for x in out),'median_train_top8_sign_agreement':S.median(x['top8_train_sign_agreement'] for x in out)}
    phase=[]
    for l,v in sorted(layers.items()):
        def delta(x,p):return x['stats']['train/zh-my/'+p]['mean_mass']-x['stats']['train/my-zh/'+p]['mean_mass']
        phase.append(corr([delta(x,'prefill_last') for x in v],[delta(x,'forced_decode') for x in v]))
    print(json.dumps({'status':'ACTUAL_STORED_EVIDENCE_REAGGREGATION','pins':pins,'whole_rows':len(rows),'bands':bands,'propagation':propagation,'factorial':factorial,'same_state_oracle':comps,'directional_route_stability':stats,'prefill_decode_train_contrast_median_pearson':S.median(phase),'adjacent':{k:adj[k] for k in ('fit_candidates','holdout_positive_lift','holdout_min3_positive_lift','interventions')},'limits':'Source-balanced historical exposed cohorts, no new inference, no raw payload rehash. Directional mass correlation is routing association only; no same-input cross-layer equivalence or semantic expert ownership.'},sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
