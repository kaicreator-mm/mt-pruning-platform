"""Small aggregate-only final evidence map; no raw observations or model calls."""
import json,hashlib,sys,statistics as st
from pathlib import Path
def read(p,h):
 b=Path(p).read_bytes();assert hashlib.sha256(b).hexdigest()==h
 return json.loads(b)
f=read(sys.argv[1],'3ea06443d23d3ac63e4a201dc157ad9c3b399a2f41bc6a0d5798cf7520888ca6')
h=read('docs/research/r38-r2/a01/layer-analysis-wave2.json','436d23cb4ca94b7629b88d3837f19de6fb2201ab87fadc0eb59ee5a1ebee2575')
assert f['group_count']==110 and f['positions']==8818 and f['observer_comparisons']==17636 and f['last_batch']==9
assert f['status']=='ACTUAL_FULL_FIT_COHORT_DIAGNOSTIC'
assert len(f['groups'])==len({g['id'] for g in f['groups']})==110
cells=['zh-my/prefill','zh-my/decode','my-zh/prefill','my-zh/decode']
d={(x['direction']+'/'+x['phase'],x['layer']):x for x in f['layers']};assert len(d)==192 and set(d)=={(c,i) for c in cells for i in range(48)}
hist={x['layer']:x for x in h['layer_results']};assert set(hist)==set(range(48))
ranks={};crosswalk={}
def rank(a):return {i:j+1 for j,i in enumerate(sorted(a,key=lambda i:(-a[i],i)))}
def rho(a,b):return 1-6*sum((a[i]-b[i])**2 for i in a)/(len(a)*(len(a)**2-1))
for c in cells:
 a=rank({i:d[c,i]['mean_distance'] for i in range(48)})
 b=rank({i:hist[i]['metrics'][c]['fusion_teacher_relative'] for i in range(48)})
 e=rank({i:hist[i]['metrics'][c]['fusion_minus_base'] for i in range(48)})
 ranks[c]=a;crosswalk[c]={'rho_historical_absolute':rho(a,b),'rho_historical_excess':rho(a,e)}
layers=[]
for i in range(48):
 layers.append(dict(layer=i,geometry='dense' if i==0 else 'moe',causal_language_function='UNKNOWN',historical_same_state_oracle=hist[i].get('same_state_oracle'),metrics={c:dict(current_distance=d[c,i]['mean_distance'],current_mapped_top8_overlap=d[c,i]['mean_overlap'],current_groups=d[c,i]['groups'],current_distance_rank=ranks[c][i],historical_excess=hist[i]['metrics'][c]['fusion_minus_base']) for c in cells}))
# Preserve three previously specified distinct hypotheses, rank research priorities, not qualified model choices.
windows=[]
for name,ids,reason in [('L15-18',[15,16,17,18],'actual historical trained comparator; mixed directional recurrence and negative global qualification'),('L3',[3],'early zh-my decode relative excess and low mapped overlap; historical same-state oracle'),('L30-33',[30,31,32,33],'distinct middle-region evidence, my-zh prefill L31 routing and historical oracles at L30/L33')]:
 n=len(ids);windows.append(dict(name=name,layers=ids,reason=reason,added_routed_visits=8*n,added_routed_visit_percent=800*n/376,added_logical_kv_mib_at_2048=4*n,cells={c:dict(current_mean_distance=st.mean(d[c,i]['mean_distance'] for i in ids),historical_mean_excess=st.mean(hist[i]['metrics'][c]['fusion_minus_base'] for i in ids),mapped_top8_overlap=st.mean(d[c,i]['mean_overlap'] for i in ids)) for c in cells}))
out=dict(status='FULL_FIT_EVIDENCE_MAP_CANDIDATE_HYPOTHESES_ONLY',fit_sha256='3ea06443d23d3ac63e4a201dc157ad9c3b399a2f41bc6a0d5798cf7520888ca6',historical_sha256='436d23cb4ca94b7629b88d3837f19de6fb2201ab87fadc0eb59ee5a1ebee2575',group_count=110,positions=8818,observer_comparisons=17636,profile_drift=f['profile_drift'],strata=f['strata'],crosswalk=crosswalk,layers=layers,loop_hypotheses=windows,engram_hypotheses=[dict(layers=[4],reason='early source/context hypothesis, historic early decode excess'),dict(layers=[15],reason='middle reference comparator, historical same-state oracle'),dict(layers=[4,15],reason='fixed-total-parameter early/middle combination, isolate placement not capacity')],limits=['diagnostic no-fusion internal states not equivalent to native-off logits','all causal functions UNKNOWN','cost arithmetic not latency/FLOP equivalence','no new model execution, training, data admission, or final candidate qualification','fit-only; independent cal/selection/fresh and A02 qualification remain required'])
p=Path(sys.argv[2]);assert not p.exists();p.write_text(json.dumps(out,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n')
print('MAP_SHA',hashlib.sha256(p.read_bytes()).hexdigest(),'LAYERS',len(layers),'CELLS',len(d))
print(json.dumps(crosswalk))
for w in windows:print(json.dumps(w))
