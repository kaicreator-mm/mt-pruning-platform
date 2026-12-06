"""D03 small-panel admission. Consume explicit scoped source review, never
infer factual correctness from chrF or equality to a teacher reference.
Candidate promotion and intervention superiority are distinct decisions."""
import collections as C, pathlib as P, sys
import r33_evidence_import as base
O=base.R/'r33-evidence-v1/d03-fact-distill-v1'
ARMS=('ce','fact');BASE=('fusion','primary_fusion');ALL=BASE+ARMS
def gate(paired,review):
 assert set(paired)==set(review)=={'fixed','dev','gap'}
 expected={'fixed':40,'dev':32,'gap':10}
 checks={a:[] for a in ARMS};counts={a:{} for a in ALL}
 for panel,n in expected.items():
  p={x['id']:x for x in paired[panel]};v={x['id']:x for x in review[panel]}
  assert len(p)==len(v)==len(paired[panel])==len(review[panel])==n and set(p)==set(v)
  for d in ('zh-my','my-zh'):
   for arm in ALL:counts[arm][panel+'/'+d]=C.Counter()
  for i,x in p.items():
   r=v[i];d=x['direction'];assert r['direction']==d and d in ('zh-my','my-zh')
   assert set(r['fact'])==set(ALL) and all(z in ('P','F','H') for z in r['fact'].values()) and r['note'].strip()
   assert set(r['collateral'])==set(ARMS)
   for arm in ARMS:assert set(r['collateral'][arm])==set(BASE) and all(z in ('P','F','H') for z in r['collateral'][arm].values())
   if panel=='fixed':
    assert r['fact']['fusion']==x['baseline_verdict']['fusion'] and r['fact']['primary_fusion']==x['baseline_verdict']['primary_fusion']
   # Same source + identical output must have same named-fact assessment.
   for a in ALL:
    assert isinstance(x[a],str)
    for b in ALL:
     if x[a]==x[b]:assert r['fact'][a]==r['fact'][b],(panel,i,a,b)
   for arm in ALL:counts[arm][panel+'/'+d][r['fact'][arm]]+=1
   for arm in ARMS:
    for b in BASE:
     if r['fact'][b]=='P' and r['fact'][arm]!='P':checks[arm].append(dict(panel=panel,id=i,reason=b+'_known_pass_lost'))
     if r['collateral'][arm][b]!='P':checks[arm].append(dict(panel=panel,id=i,reason=b+'_collateral_'+r['collateral'][arm][b]))
    if x['finishes'][arm]!='eos':checks[arm].append(dict(panel=panel,id=i,reason='non_eos'))
    if panel=='fixed' and x['role']=='held' and x['baseline_verdict']['target']=='P' and r['fact']['primary_fusion']=='F':
     counts[arm][panel+'/'+d]['eligible_recovery']+=1
     if r['fact'][arm]=='P':counts[arm][panel+'/'+d]['recovery']+=1
    if panel=='gap' and r['fact']['fusion']=='F' and r['fact'][arm]=='P':
     counts[arm][panel+'/'+d]['recovery']+=1
 for arm in ARMS:
  for d,n in [('zh-my',4),('my-zh',6)]:
   c=counts[arm]['fixed/'+d];assert c['eligible_recovery']==n
   if c['recovery']<1:checks[arm].append(dict(direction=d,reason='no_fixed_held_recovery'))
  # Gap10 measures transfer but does not replace the fixed40 protection gate.
  if sum(counts[arm]['gap/'+d]['recovery'] for d in ('zh-my','my-zh'))<1:
   checks[arm].append(dict(panel='gap',reason='no_new_source_recovery'))
 admitted={a:not checks[a] for a in ARMS}
 # Fact objective superiority is a paired, descriptive claim, not required
 # for a successful CE arm to be a candidate. No direction may lose P count.
 deltas={k:counts['fact'][k]['P']-counts['ce'][k]['P'] for k in counts['fact']}
 superiority=admitted['fact'] and all(v>=0 for v in deltas.values()) and any(v>0 for v in deltas.values())
 return dict(admitted=admitted,blockers=checks,counts={a:{k:dict(v) for k,v in z.items()} for a,z in counts.items()},fact_minus_ce_pass=deltas,fact_objective_superiority_scoped=superiority)
def main():
 p=base.js(O/'paired-result.json');assert p['status']=='ACTUAL_D03_PAIRED_OUTPUTS_PENDING_FACT_REVIEW'
 v=base.js(O/'source-review.json');assert v['paired_sha256']==base.sha(O/'paired-result.json')
 assert len(p['files'])==600 and len(p['prior_files'])==804
 assert all(base.sha(base.R/n)==h for n,h in {**p['files'],**p['prior_files']}.items())
 g=gate(p['rows'],v['rows']);g.update(status='ACTUAL_D03_SCOPED_SMALL_PANEL_GATE',paired_sha256=v['paired_sha256'],review_sha256=base.sha(O/'source-review.json'),limits='Scoped builder source-fact review; not independent gold. H is not a pass. Passing arm may only proceed to required larger native200 and resource gates; no H01. Fact objective superiority is descriptive on these panels, not isolated component attribution.')
 print('GATE',base.dump(O/'semantic-gate.json',g),g,flush=True)
if __name__=='__main__':main()
