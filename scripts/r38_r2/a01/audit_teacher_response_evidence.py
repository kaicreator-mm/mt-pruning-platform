"""Read existing fit-only teacher responses; provenance and completion, not correctness."""
import json,hashlib,pathlib as P,collections as C,sys,unicodedata as U
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def th(s):return hashlib.sha256(s.encode()).hexdigest()
def norm(s):return ''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
def run(R,contract):
 assert sha(contract)=='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0'
 c=json.loads(contract.read_text());fit={r['source_id'].removeprefix('ALT:').removeprefix('t:'):r for r in c['rows'] if r['role']=='fit' and r['train_allowed'] and not r['protected']}
 assert len(fit)==110
 D=R/'r30-teacher-alt480-v1/K128q4';journal=D/'runs.jsonl';assert sha(journal)=='7b18c9c7c971e5a25bf636b18fb8642095f4b0f3cb71d9843c7367b39c26f238'
 panel=R/'r30-distill-v3/panels/alt-train480.json';sources={r['alt_id']:r for r in json.loads(panel.read_text())['rows'] if r['alt_id'] in fit};assert set(sources)==set(fit)
 stats=C.defaultdict(C.Counter);seen=set();repeats=[];primary={}
 for r in map(json.loads,journal.open()):
  k=r['id'].removeprefix('t:')
  if k not in fit:continue
  a=fit[k];s=sources[k]
  assert r['direction']==a['direction'] and r['model_sha256']==c['baseline']['models']['teacher']['sha256']
  assert th(s['source'])==a['source_sha256'] and th(s['reference'])==a['reference_sha256']
  d=P.Path(r['request_directory']);d=d if d.is_absolute() else D/d;assert d.resolve().parent==D.resolve()
  q=d/'request.json';p=d/'response.json';assert sha(q)==r['request_sha256'] and sha(p)==r['response_sha256']
  x=json.loads(p.read_text());assert json.loads(q.read_text())['prompt']==s['prompt_ids']
  assert x['content']==r['text'] and x['content'].strip() and not x['truncated'] and r['finish']=='eos'
  if r['repeat']:
   repeats.append((k,th(x['content']),r['tokens']))
   continue
  assert k not in seen;seen.add(k);primary[k]=(th(x['content']),r['tokens'])
  t=stats[a['direction']];t['primary_complete']+=1;t['target_kind_'+a['target_kind']]+=1
  t['teacher_equals_reference_exact']+=int(x['content']==s['reference'])
  t['teacher_equals_reference_normalized']+=int(norm(x['content'])==norm(s['reference']))
  if a['target_kind']=='LOCAL_K128_ALT_DISTILLATION':
   assert th(x['content'])==a['target_sha256'];t['distillation_target_exact']+=1
  else:
   assert th(s['reference'])==a['target_sha256'];t['human_target_exact']+=1
 assert seen==set(fit)
 return {'status':'ACTUAL_FIT_RESPONSE_COMPLETION_AND_TARGET_PROVENANCE_PASS','contract_sha256':sha(contract),'journal_sha256':sha(journal),'source_panel_sha256':sha(panel),'primary_groups':len(seen),'repeat_requests':len(repeats),'repeat_text_and_token_identity_matches':sum(primary[k]==(h,t) for k,h,t in repeats),'direction_counts':{k:dict(v) for k,v in stats.items()},'teacher_correctness':'NOT_ESTABLISHED','fusion_same_prefix_states':'NOT_ESTABLISHED','new_model_runs':0,'new_teacher_calls':0,'new_updates':0,'limits':'Only exact fit rows; no text exported. EOS/nontruncation and target provenance are not correctness. Reference string equality is a descriptive check, not a translation quality metric; no new labels or data admission.'}
if __name__=='__main__':P.Path(sys.argv[3]).write_text(json.dumps(run(P.Path(sys.argv[1]),P.Path(sys.argv[2])),indent=2)+'\n')
