"""I59 frozen source-fact and collateral gate. No automatic semantic labeling."""
import collections, hashlib, json, pathlib as P, sys
R=P.Path.home()/'.cache/mt-pruning'; D=R/'r32-capability-recovery-v2'; W=D/'i58-primary-cohort-v1'; O=D/'i64-stored-direct-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,p
 return json.loads(p.read_text())
def gate(base,paired,review):
 b={r['id']:r for r in base};p={r['id']:r for r in paired};v={r['id']:r for r in review}
 assert len(b)==len(p)==len(v)==len(base)==len(paired)==len(review)==40 and set(b)==set(p)==set(v)
 counts={d:collections.Counter() for d in ('zh-my','my-zh')};blocks=[];recover=[]
 for i,r in b.items():
  q=p[i];s=v[i];d=q['direction'];c=counts[d]
  assert d in counts and q['role']==r['role']==s['role'] and s['fact'] in ('P','F','H') and s['collateral_primary'] in ('P','F','H') and s['collateral_fusion'] in ('P','F','H') and s['note'].strip()
  c['rows']+=1;c['fact_'+s['fact']]+=1
  if r['role']=='held' and r['target']=='P' and r['primary_fusion']=='F':
   c['held_fail_baseline']+=1
   if s['fact']=='P':c['held_recovered']+=1;recover.append(i)
  for k in ('primary_fusion','fusion'):
   if r[k]=='P':
    c[k+'_known_pass']+=1
    if s['fact']=='P':c[k+'_retained']+=1
    else:blocks.append(dict(id=i,reason=k+'_known_pass_lost',verdict=s['fact']))
  for k in ('collateral_primary','collateral_fusion'):
   c[k+'_'+s[k]]+=1
   if s[k]!='P':blocks.append(dict(id=i,reason=k,verdict=s[k]))
  if q['primary_direct_finish']!='eos':blocks.append(dict(id=i,reason='non_eos'))
  else:c['eos']+=1
 assert sum(c['primary_fusion_known_pass'] for c in counts.values())==19
 assert [counts[d]['held_fail_baseline'] for d in ('zh-my','my-zh')]==[4,6]
 for d,c in counts.items():
  assert c['rows']==20
  if c['held_recovered']<1:blocks.append(dict(direction=d,reason='no_complete_held_recovery'))
 return dict(admitted=not blocks,counts={d:dict(c) for d,c in counts.items()},recovered=recover,blockers=blocks)
def main():
 b=rd(W/'baseline-verdicts.json');assert b['result_sha256']=='78cfaf53367ea09a5fb27a1e4b93a211df33b7c28fa923d53712e0ee3efc4f9e'
 plan=rd(W/'training-plan.json','592708ab97a06cad5b3eb6381396a880653fe62ae55509f2ef7db812a4ef890a');assert sha(W/'baseline-verdicts.json')==plan['baseline_verdict_sha256']
 paired=rd(O/'paired-result.json');assert paired['status']=='ACTUAL_I64_FIXED40_PENDING_SEMANTIC_GATE'
 v=rd(O/'source-verdicts.json');assert v['paired_result_sha256']==sha(O/'paired-result.json') and v['baseline_verdict_sha256']==sha(W/'baseline-verdicts.json')
 assert len(paired['files'])==126 and len(paired['prior_files'])==372 and len(paired['nf4_files'])==126
 assert all(sha(R/n)==h for n,h in {**paired['files'],**paired['prior_files'],**paired['nf4_files']}.items())
 result=gate(b['rows'],paired['rows'],v['rows']);result.update(status='ACTUAL_I64_SCOPED_GATE',paired_result_sha256=v['paired_result_sha256'],verdict_sha256=sha(O/'source-verdicts.json'),limits='Preliminary scoped builder review; not human gold or independent; even pass only admits separate I56/I57 regression check. No native200 or product promotion.')
 with (O/'semantic-gate.json').open('x') as f:json.dump(result,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
 print('GATE',sha(O/'semantic-gate.json'),json.dumps(result),flush=True)
if __name__=='__main__':main()
