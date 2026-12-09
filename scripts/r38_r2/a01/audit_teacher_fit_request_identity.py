"""Actual request-prompt identity for previously admitted fit rows only."""
import hashlib,json,pathlib as P,collections as C,sys
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def th(s):return hashlib.sha256(s.encode()).hexdigest()
def run(R,contract):
 c=json.loads(contract.read_text());assert sha(contract)=='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0'
 fit={r['source_id'].removeprefix('ALT:').removeprefix('t:'):r for r in c['rows'] if r['role']=='fit'}
 assert len(fit)==110 and all(r['train_allowed'] and not r['protected'] for r in fit.values())
 D=R/'r30-teacher-alt480-v1/K128q4';j=D/'runs.jsonl';assert sha(j)=='7b18c9c7c971e5a25bf636b18fb8642095f4b0f3cb71d9843c7367b39c26f238'
 panel=R/'r30-distill-v3/panels/alt-train480.json';sources={r['alt_id']:r for r in json.loads(panel.read_text())['rows'] if r['alt_id'] in fit}
 assert set(sources)==set(fit)
 records=[];seen=set()
 for r in map(json.loads,j.open()):
  k=r['id'].removeprefix('t:')
  if k not in fit:continue
  f=fit[k];s=sources[k];assert r['direction']==f['direction'] and r['model_sha256']==c['baseline']['models']['teacher']['sha256']
  assert th(s['source'])==f['source_sha256'] and th(s['reference'])==f['reference_sha256']
  d=P.Path(r['request_directory']);d=d if d.is_absolute() else D/d
  assert d.resolve().parent==D.resolve()
  q=d/'request.json';a=d/'response.json';assert sha(q)==r['request_sha256'] and sha(a)==r['response_sha256']
  req=json.loads(q.read_text());assert req['prompt']==s['prompt_ids']
  records.append({'id':k,'direction':f['direction'],'repeat':r['repeat'],'prompt_tokens':len(req['prompt']),'request_sha256':sha(q),'response_sha256':sha(a),'finish':r['finish'],'target_kind':f['target_kind']})
  seen.add(k)
 assert seen==set(fit)
 return {'status':'ACTUAL_HISTORICAL_TEACHER_REQUEST_IDENTITY_PASS','contract_sha256':sha(contract),'journal_sha256':sha(j),'source_panel_sha256':sha(panel),'fit_groups':len(seen),'matched_requests':len(records),'direction_groups':dict(C.Counter(f['direction'] for f in fit.values())),'request_prompt_identity':'EXACT_SAME_SOURCE_PROMPT_IDS','reference_source_hashes':'EXACT','request_response_files':'EXACT','teacher_correctness':'NOT_ESTABLISHED','fusion_same_prefix_states':'NOT_ESTABLISHED','new_teacher_calls':0,'new_model_runs':0,'new_updates':0,'records':records,'limits':'No held raw text consumed or exported; only fit row prompt equality and historical request/response identity. No correctness label or new model authority.'}
if __name__=='__main__':P.Path(sys.argv[3]).write_text(json.dumps(run(P.Path(sys.argv[1]),P.Path(sys.argv[2])),indent=2)+'\n')
