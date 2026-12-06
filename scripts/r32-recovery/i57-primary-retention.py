"""I57 fixed I54 fact/retention transfer: reuse overlap, no model or mask changes."""
import pathlib as P,json,hashlib,sys,collections
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';O=D/'i57-primary-retention-v1';RUN=R/'r32-i57-primary-retention-v1'
H=D/'i54-functional-composition-v1';F=D/'i56-primary-transfer-v1'
MODEL='14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,p
 return json.loads(p.read_text())
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def inputs():
 a=rd(H/'paired-result.json','105c1efd17b7ffd0948a69b9bf3c2682e0a3df9990bb3a864652d3451891eb5d')
 b=rd(F/'paired-result.json','0ce0d7a263cbf7c21f07de986347ec91e6edc471af4724542c1c1a7f9f60f6bc')
 p=rd(H/'panel.json','4f0ce89ffa1121f62aa89271a85c69ff7f43c206040af8176c1dd8c84545d7cb')
 by={r['id']:r for r in p['rows']};old={r['id']:r for r in b['rows']};rows={r['id']:r for r in a['rows']}
 assert len(by)==len(rows)==20 and set(by)==set(rows)
 overlap=set(by)&set(old);assert overlap=={'gemini-scale01-zh-my-000843'}
 assert collections.Counter((r['role'],r['direction']) for r in rows.values())=={(k,d):n for k,n in [('held',4),('retention',6)] for d in ('zh-my','my-zh')}
 for i in overlap:assert rows[i]['source']==old[i]['source'] and rows[i]['fusion']==old[i]['fusion']
 return a,b,by,old,rows,overlap
def prepare():
 a,b,by,old,rows,overlap=inputs()
 O.mkdir(mode=0o700)
 dump(O/'panel.json',dict(status='I57_FIXED_I54_MINUS_EXACT_I56_OVERLAP',rows=[r for i,r in by.items() if i not in overlap]))
 print('PANEL',sha(O/'panel.json'),flush=True)
def analyze():
 from sacrebleu.metrics import CHRF
 a,b,by,old,rows,overlap=inputs()
 panel=rd(O/'panel.json');assert panel['rows']==[r for i,r in by.items() if i not in overlap]
 ep=rd(O/'eval-plan.json');assert ep['panel_sha256']==sha(O/'panel.json') and ep['rows']==19 and ep['max_requests']==21
 assert {m['name']:m['sha256'] for m in ep['models']}=={'primary_fusion':MODEL}
 c=rd(RUN/'complete.json');e=rd(RUN/'result.json',c['result_sha256']);assert c['requests']==21 and e['rows']==19
 prior={**a['prior_files'],**b['files'],**b['prior_files']}
 assert all(sha(R/n)==h for n,h in prior.items())
 files={};out={};requests={}
 j=RUN/'primary_fusion/runs.jsonl';assert sha(j)==e['metrics']['primary_fusion']['journal_sha256']
 for line in j.read_text().splitlines():
  r=json.loads(line);i=r['id'];assert i in by and i not in overlap and r['model_sha256']==MODEL
  f=j.parent/r['request_directory']
  for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
   q=f/n;assert sha(q)==r[k],q;files[str(q.relative_to(R))]=r[k]
  req=rd(f/'request.json');res=rd(f/'response.json')
  assert req['prompt']==by[i]['prompt_ids'] and res['tokens']==r['raw_tokens'] and res['content'].strip()==r['text'].strip()
  if i in requests:assert req==requests[i]
  else:requests[i]=req
  if r['repeat']:
   assert out[i]['raw_tokens']==r['raw_tokens'] and out[i]['text']==r['text'];continue
  assert i not in out;out[i]=r
 assert set(out)==set(by)-overlap and len(files)==63
 for i in overlap:
  j=R/'r32-i56-primary-transfer-v1/primary_fusion/runs.jsonl'
  r=next(r for r in map(json.loads,j.read_text().splitlines()) if r['id']==i and not r['repeat'])
  assert r['model_sha256']==MODEL and r['text']==old[i]['primary_fusion']
  f=j.parent/r['request_directory']/'request.json';assert prior[str(f.relative_to(R))]==sha(f)
  requests[i]=rd(f);out[i]=r
 for i,r in rows.items():
  j=R/('r32-'+r['baseline_origin'])/'fusion/runs.jsonl';oldid=i+(':raw' if r['baseline_origin'].startswith('i50') else '')
  hits=[x for x in map(json.loads,j.read_text().splitlines()) if x['id']==oldid and not x['repeat']];assert len(hits)==1
  f=j.parent/hits[0]['request_directory']/'request.json';assert prior[str(f.relative_to(R))]==sha(f) and rd(f)==requests[i] and hits[0]['text']==r['fusion']
  r['primary_fusion']=out[i]['text'];r['primary_fusion_finish']=out[i]['finish'];r['reused_i56']=i in overlap
 metric=CHRF(word_order=2);scores={}
 for role in ('held','retention'):
  scores[role]={}
  for d in ('zh-my','my-zh'):
   rs=[r for r in rows.values() if r['role']==role and r['direction']==d]
   scores[role][d]={k:metric.corpus_score([r[k] for r in rs],[[r['target'] for r in rs]]).score for k in ('teacher','fusion','precision','ordinary','primary_fusion')}
 dump(O/'result.json',dict(status='ACTUAL_I57_FIXED_TRANSFER_PENDING_SOURCE_REVIEW',rows=list(rows.values()),files=files,prior_files=prior,scores=scores,metrics=e['metrics'],eval_sha256=c['result_sha256'],limits='19 new requests on historical exposed I54 sources and one exact overlap reused, not independent. I56 collateral loss remains recorded; no automatic native200/promotion. Same fixed I54 facts and retention, no post-output subset selection.'))
 print('RESULT',sha(O/'result.json'),len(files),len(prior),json.dumps(scores),flush=True)
if __name__=='__main__':{'prepare':prepare,'analyze':analyze}[sys.argv[1]]()
