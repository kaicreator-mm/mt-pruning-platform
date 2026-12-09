import json,hashlib,statistics as st,collections
from pathlib import Path
O=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
p=O/'plan.json';f=O/'fit-cohort-through-08.json'
assert sha(p)=='03d84c00f4c15dd8f64f61dcd1a3f23f76924460e61c34a4d6825e88d97348c1'
assert sha(f)=='5dbdf66730d46a70f4563ba26b7727e8b9cbfc5d9f9591ea181992959e1de075'
plan=json.loads(p.read_text());fit=json.loads(f.read_text())
r={g['id']:g for g in plan['rows']};m={g['id']:g for g in fit['groups']}
assert len(r)==110 and len(m)==98
assert set(m)=={k for b in plan['batches'][:9] for k in b['rows']}
def group(g):
 return (g['direction'],g['target_kind'])
def desc(gs):
 if not gs:return None
 delta=[g['student_nll']-g['teacher_nll'] for g in gs]
 c=collections.Counter()
 for g in gs:c.update(g['counts'])
 return dict(groups=len(gs),mean_delta=st.mean(delta),median_delta=st.median(delta),student_lower=sum(d<0 for d in delta),teacher_top1=(c['both_match']+c['teacher_only'])/c['positions'],student_top1=(c['both_match']+c['student_only'])/c['positions'],target_positions=c['positions'])
out=[]
for d,k in sorted({group(g) for g in m.values()}):
 allrows=sorted([g for g in r.values() if group(g)==(d,k)],key=lambda g:(len(g['prompt_ids'])+len(g['prefix']),g['id']))
 # Fixed rank halves defined from all authorized plan lengths, not observed NLL.
 cut=len(allrows)//2
 for label,rr in [('shorter',allrows[:cut]),('longer',allrows[cut:])]:
  gs=[m[g['id']] for g in rr if g['id'] in m]
  out.append(dict(direction=d,target_kind=k,length_stratum=label,planned=len(rr),missing=len(rr)-len(gs),length_min=min(len(g['prompt_ids'])+len(g['prefix']) for g in rr),length_max=max(len(g['prompt_ids'])+len(g['prefix']) for g in rr),metrics=desc(gs)))
report=dict(status='ACTUAL_FIT98_LENGTH_STRATIFIED_DESCRIPTIVE',cells=out,fit_sha=sha(f),plan_sha=sha(p),limits='Full authorized fixed plan rank halves within direction and target kind; partial observed length strata, not random or held out. Input lengths include formatting. NLL and token agreement only. No causal or quality claim.')
q=O/'fit98-length-diagnostic.json'
with q.open('x') as h:json.dump(report,h,sort_keys=True,allow_nan=False)
print('SHA',sha(q),'SCRIPT',sha(O/'analyze_fit98_length.py'))
for x in out:print(json.dumps(x,ensure_ascii=False))
