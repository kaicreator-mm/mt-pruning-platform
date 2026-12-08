"""Read existing admitted fit IDs and teacher journal metadata; no teacher calls."""
import hashlib,json,pathlib as P,collections as C,sys
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(contract,root):
 c=json.loads(contract.read_text())
 fit={r['source_id'].removeprefix('ALT:').removeprefix('t:'):r for r in c['rows'] if r['role']=='fit'}
 assert len(fit)==110 and all(r['train_allowed'] and not r['protected'] for r in fit.values())
 j=root/'K128q4/runs.jsonl'
 done=json.loads((root/'K128q4/complete.json').read_text())
 assert sha(j)==done['journal_sha256']
 expected=c['baseline']['models']['teacher']['sha256']
 seen=C.defaultdict(list)
 for ln in j.read_text().splitlines():
  r=json.loads(ln);id=r['id'].removeprefix('t:')
  if id not in fit:continue
  f=fit[id]
  assert r['model_sha256']==expected and r['direction']==f['direction']
  seen[id].append({k:r[k] for k in ('repeat','request_sha256','response_sha256','finish')})
 stats={}
 for d in ('zh-my','my-zh'):
  ids=[i for i,r in fit.items() if r['direction']==d];matched=[i for i in ids if i in seen]
  stats[d]={'fit_groups':len(ids),'teacher_id_direction_model_matches':len(matched),'journal_records':sum(len(seen[i]) for i in matched),'missing':len(ids)-len(matched),'repeat_groups':sum(len(seen[i])>1 for i in matched)}
 return {'status':'ACTUAL_HISTORICAL_TEACHER_METADATA_CROSSWALK_ONLY','contract_sha256':sha(contract),'journal_sha256':sha(j),'teacher_model_sha256':expected,'direction_counts':stats,'matched_fit_id_count':len(seen),'journal_records_total':done['requests'],'journal_unique_ids_total':done['unique_ids'],'request_input_equivalence':'NOT_ESTABLISHED','teacher_correctness':'NOT_ESTABLISHED','paired_fusion_same_prefix_states':'NOT_ESTABLISHED','new_teacher_calls':0,'new_model_runs':0,'new_updates':0,'limits':'Only exact ID, direction, model and historical journal identity; no teacher/student correctness, exact input/prefix equality or new calibration admission. Nonfit text not used or exported.'}
if __name__=='__main__':P.Path(sys.argv[3]).write_text(json.dumps(run(P.Path(sys.argv[1]),P.Path(sys.argv[2])),indent=2)+'\n')
