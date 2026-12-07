"""Resolve the exact identified cross-role delta; no training or admission."""
import collections as C,hashlib as H,json,pathlib as P,sys
def sha(p):return H.sha256(P.Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(P.Path(p).read_text())
def reconcile(plan,audit,actual):
 assert sha(plan)=='642d28937566703e386f737b019e2b781cd2de8bb3d26120def7e884fb74c81f'
 assert sha(audit)=='b75fa6f81b941526475658aabae4c653568d918db2093f56d9652605627d8958'
 a=read(audit);p=read(plan);ids={i for s in p['selected_proposal']['steps'] for i in s['ids']}
 assert len(ids)==128
 matches=set(a['proposed_R31_fit_id_matches']);assert len(matches)==27 and matches<=ids
 rows=[json.loads(l) for l in P.Path(actual).read_text().splitlines()]
 groups=C.defaultdict(list)
 for r in rows:
  f=a['files'][r['file']]
  assert r['sha256']==f['sha256'] and r['id'] in f['proposed_r31_fit_id_matches']
  assert r['identity_fields']
  if r not in groups[r['id']]:groups[r['id']].append(r)
 assert set(groups)==matches
 for f,v in a['files'].items():
  assert {r['id'] for r in rows if r['file']==f}==set(v['proposed_r31_fit_id_matches'])
 result=[]
 for i,records in sorted(groups.items()):
  roles={r['role'] for r in records}
  train=any(r['file'].endswith('/training-plan.json') and r['role'] in ('fit','replay') for r in records)
  only_training=all(r['file'].endswith(('/cohort.json','/training-plan.json')) and r['role'] in ('fit','replay') for r in records)
  if roles&{'held','retention'}:status='EXCLUDE_HISTORICAL_HELD_OR_RETENTION'
  elif train and only_training:status='KEEP_CONDITIONAL_HISTORICAL_TRAIN_ONLY'
  else:status='QUARANTINE_DIAGNOSTIC_OR_UNPROVEN_ROLE'
  result.append({'id':i,'direction':i.split('scale01-')[1].rsplit('-',1)[0],'disposition':status,'evidence':records})
 counts=dict(C.Counter(x['disposition'] for x in result))
 assert counts=={'EXCLUDE_HISTORICAL_HELD_OR_RETENTION':6,'KEEP_CONDITIONAL_HISTORICAL_TRAIN_ONLY':7,'QUARANTINE_DIAGNOSTIC_OR_UNPROVEN_ROLE':14}
 blocked={x['id'] for x in result if not x['disposition'].startswith('KEEP_')}
 assert len(blocked)==20
 remaining=ids-blocked
 bydir=lambda s:dict(C.Counter(i.split('scale01-')[1].rsplit('-',1)[0] for i in s))
 c=bydir(remaining)
 return {'status':'ROLE_DELTA_RECONCILED_OLD_PROPOSAL_NOT_EXECUTABLE','plan_sha256':sha(plan),'audit_sha256':sha(audit),'actual_metadata_sha256':sha(actual),'records':result,'counts':counts,'removed_by_direction':bydir(blocked),'remaining_conditional_by_direction':c,'replacement_needed_for_original_64_each':{d:64-n for d,n in c.items()},'remaining_count':len(remaining),'formal_admitted':0,'schedule_status':'INVALID_FOR_EXECUTION_PENDING_EXACT_REBIND','limits':['Conditional training-only retention is not all-history or semantic qualification; permissions and independent custody remain unresolved.','Diagnostic/uncertain role is quarantined conservatively, not a finding of incorrect source/target. Preserve all historical files.','No replacement selected: Wave01 specific service permission still unresolved; avoid another speculative schedule. Rebind one eligible exact source set before D02 freeze, including lawful R30/ALT alternative if necessary.','No private controls or new evaluation content accessed; no GPU, training, changes to original DAG or gates.']}
if __name__=='__main__':
 x=reconcile(*sys.argv[1:4]);P.Path(sys.argv[4]).write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in x.items() if k not in ('records','limits')},ensure_ascii=False))
