"""Verified contiguous A01 fit-only cohort aggregation; no role admission."""
import collections,json,statistics as st,sys,hashlib
from pathlib import Path
import numpy as np
from compare_batch import O,read,sha
def require(c,m):
 if not c: raise ValueError(m)
end=int(sys.argv[1]);require(0<=end<=9,'batch index')
require(sha(O/'plan.json')=='03d84c00f4c15dd8f64f61dcd1a3f23f76924460e61c34a4d6825e88d97348c1','plan')
p=json.loads((O/'plan.json').read_text());rows={r['id']:r for r in p['rows']}
require(len(rows)==110,'plan cohort')
metrics=[];pins={};layergroups=collections.defaultdict(list);seen=set();drift=collections.Counter();observer=0;positions=0
for i in range(end+1):
 n=f'{i:02}';d=O/f'fusion-disabled-{n}';f=d/'result.json';r=json.loads(f.read_text());pins[str(f.relative_to(O))]=sha(f)
 q=p['batches'][i]
 require(r['status']=='ACTUAL_FIXED_PREFIX_BATCH_TECHNICAL_PASS' and r['observer_failures']==0,'observer gate')
 require([g['id'] for g in r['groups']]==q['rows'] and sum(g['positions'] for g in r['groups'])==q['positions'],'batch identity')
 require(len(r['files'])==4*len(q['rows']),'diagnostic trace count')
 for g in r['groups']:
  require(g['observer_failures']==0 and max(g['observer_max_abs'])<=.002,'group gate')
  require(len(g['layers'])==96 and {(l['layer'],l['phase']) for l in g['layers']}=={(k,h) for k in range(48) for h in ('prefill','decode')},'layer coverage')
  observer+=2*g['positions'];positions+=g['positions']
 if i==0:
  require(pins[str(f.relative_to(O))]=='75c31c55e036e3ae59ea1b16c82f54cf84910d2f760197436caefe9b2907a8ab','batch0 pin')
  base=O/'batch-00';sfile=base/'result.json';require(sha(sfile)=='9c89de8135dc2ac10157f4e2ee6e482703d16f01030c99d7ec38ef465f5ceb3a','native0 pin')
  native=json.loads(sfile.read_text())['files']
  driftfile=O/'fusion-disabled-profile-drift.json';require(sha(driftfile)=='0db330ee8ed1da0ec8f6055289d139c4efe95ea2ac1815d1c0a21cc975b0fc16','drift0 pin')
  for a in json.loads(driftfile.read_text()):
   drift.update(positions=a['positions'],argmax_same=a['argmax_matches'],within_abs_002=a['positions_le_002'])
  pins[driftfile.name]=sha(driftfile)
 else:
  base=O/f'native-off-{n}';sfile=O/f'dual-profile-{n}-result.json';s=json.loads(sfile.read_text())
  require(s['status']=='ACTUAL_SEPARATE_PROFILE_DIAGNOSTIC_NOT_EQUIVALENCE' and s['diagnostic_result_sha256']==pins[str(f.relative_to(O))],'dual binding')
  require(len(s['groups'])==2*len(q['rows']) and len(s['native_files'])==2*len(q['rows']),'dual count')
  require({(g['id'],g['model']) for g in s['groups']}=={(k,m) for k in q['rows'] for m in ('teacher','student')},'dual group identity')
  native=s['native_files']
  for a in s['groups']:
   drift.update({k:a['counts'][k] for k in ('positions','argmax_same','within_abs_002')})
 pins[str(sfile.relative_to(O))]=sha(sfile)
 for j,k in enumerate(q['rows']):
  require(k not in seen,'duplicate group');seen.add(k)
  row=rows[k];g=r['groups'][j];require(row['direction']==g['direction'],'direction')
  c=collections.Counter();losses=[[],[]]
  fs=[base/m/f'{j}-0.bin' for m in ('teacher','student')]
  for z in fs:require(sha(z)==native[str(z.relative_to(O))],'native trace sha')
  seq=row['prompt_ids']+row['prefix']+[120025];start=len(row['prompt_ids'])
  for (pos,t,_),(ps,s,_) in zip(read(fs[0],row,128,0),read(fs[1],row,64,0),strict=True):
   require(pos==ps,'same position')
   if pos<start-1:continue
   y=seq[pos+1];a=int(t.argmax())==y;b=int(s.argmax())==y
   c['positions']+=1;c['both_match']+=int(a and b);c['teacher_only']+=int(a and not b);c['student_only']+=int(b and not a);c['neither']+=int(not a and not b)
   for z,v in enumerate((t,s)):
    x=v.astype(np.float64);losses[z].append(float(np.log(np.exp(x-x.max()).sum())+x.max()-x[y]))
  require(c['positions']==len(row['prefix'])+1,'target coverage')
  metrics.append(dict(id=k,direction=row['direction'],target_kind=row['target_kind'],counts=dict(c),teacher_nll=st.mean(losses[0]),student_nll=st.mean(losses[1])))
  for l in g['layers']:layergroups[row['direction'],l['phase'],l['layer']].append(l)
require(seen=={k for b in p['batches'][:end+1] for k in b['rows']},'contiguous cohort')
require(observer==2*positions==drift['positions'],'comparison count')
if end==9:require(seen==set(rows) and len(seen)==110 and positions==8818 and collections.Counter(g['direction'] for g in metrics)=={'zh-my':55,'my-zh':55},'full cohort')
strata=[]
for d,k in sorted({(g['direction'],g['target_kind']) for g in metrics}):
 gs=[g for g in metrics if (g['direction'],g['target_kind'])==(d,k)];c=collections.Counter()
 for g in gs:c.update(g['counts'])
 strata.append(dict(direction=d,target_kind=k,groups=len(gs),counts=dict(c),mean_teacher_nll=st.mean(g['teacher_nll'] for g in gs),mean_student_nll=st.mean(g['student_nll'] for g in gs),student_group_nll_lower=sum(g['student_nll']<g['teacher_nll'] for g in gs)))
layers=[]
for (d,h,l),gs in sorted(layergroups.items()):
 layers.append(dict(direction=d,phase=h,layer=l,groups=len(gs),mean_distance=st.mean(g['mean_relative_state_distance'] for g in gs),mean_overlap=st.mean(g['mean_original_expert_overlap'] for g in gs) if l else None))
out=dict(status='ACTUAL_FULL_FIT_COHORT_DIAGNOSTIC' if end==9 else 'ACTUAL_PARTIAL_FIT_COHORT_DIAGNOSTIC',last_batch=end,group_count=len(seen),positions=positions,observer_comparisons=observer,profile_drift=dict(drift),pins=pins,strata=strata,groups=metrics,layers=layers,limits='Native unobserved logits and separate no-fusion internal state summaries. Reverify native trace hashes; diagnostic trace hashes consumed via prior receipts, not independently rehashed here. Fit-only target agreement, not translation quality, causal ownership, qualification or deployment equivalence.')
f=O/f'fit-cohort-through-{end:02}.json'
with f.open('x') as h:json.dump(out,h,sort_keys=True,allow_nan=False)
print('SHA',sha(f),'SCRIPT',sha(O/'aggregate_fit_cohort.py'),'GROUPS',len(seen),'POSITIONS',positions,'DRIFT',dict(drift))
print(json.dumps(strata,ensure_ascii=False))
for d in ('zh-my','my-zh'):
 for h in ('prefill','decode'):
  a=[x for x in layers if x['direction']==d and x['phase']==h]
  print(d,h,'DISTANCE',[(x['layer'],round(x['mean_distance'],5)) for x in sorted(a,key=lambda x:-x['mean_distance'])[:5]],'OVERLAP',[(x['layer'],round(x['mean_overlap'],5)) for x in sorted([x for x in a if x['layer']],key=lambda x:x['mean_overlap'])[:5]])
