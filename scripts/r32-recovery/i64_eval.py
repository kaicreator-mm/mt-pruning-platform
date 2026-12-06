"""I64 fixed all40 matched NF4/stored candidate comparison, reuse exact I58 actual baselines."""
import pathlib as P,json,hashlib,collections,sys
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=D/'i58-primary-cohort-v1';O=D/'i64-stored-direct-v1';RUN=R/'r32-i64-stored-eval-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,p
 return json.loads(p.read_text())
def verify_request(req,base,prompt):
 assert req==base and req['prompt']==prompt and req['temperature']==0 and req['top_k']==1
def main():
 from sacrebleu.metrics import CHRF
 baseline=rd(W/'baseline-result.json','78cfaf53367ea09a5fb27a1e4b93a211df33b7c28fa923d53712e0ee3efc4f9e')
 panel=rd(W/'panel.json','93404afad0ea9cf1949691fa1b32b9e1b8077d5a2309c24875d929bb165e1c2b')
 by={r['id']:r for r in panel['rows']};rows=baseline['rows'];assert len(by)==len(rows)==40 and set(by)=={r['id'] for r in rows}
 prior=baseline['files'];assert len(prior)==372 and all(sha(R/n)==h for n,h in prior.items())
 export=rd(O/'export-result.json');assert export['status']=='ACTUAL_I64_STORED_MATCHED_EXPORT' and export['targets']==336 and export['untouched']==430
 model=export['output_sha256'];ep=rd(O/'eval-plan.json');assert ep['panel_sha256']==sha(W/'panel.json') and ep['rows']==40 and ep['max_requests']==42 and {m['name']:m['sha256'] for m in ep['models']}=={'stored_direct':model}
 c=rd(RUN/'complete.json');e=rd(RUN/'result.json',c['result_sha256']);assert c['requests']==42 and e['rows']==40
 j=R/'r32-i58-primary-baseline-v1/primary_fusion/runs.jsonl';assert sha(j)==baseline['metrics']['primary_fusion']['journal_sha256']
 old={r['id']:r for r in map(json.loads,j.read_text().splitlines()) if not r['repeat']};assert set(old)==set(by)
 reqs={}
 for i,r in old.items():
  p=j.parent/r['request_directory']/'request.json';assert prior[str(p.relative_to(R))]==sha(p)
  reqs[i]=rd(p)
 files={};out={}
 j=RUN/'stored_direct/runs.jsonl';assert sha(j)==e['metrics']['stored_direct']['journal_sha256']
 for r in map(json.loads,j.read_text().splitlines()):
  i=r['id'];assert i in by and r['model_sha256']==model
  f=j.parent/r['request_directory']
  for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
   p=f/n;assert sha(p)==r[k];files[str(p.relative_to(R))]=r[k]
  req=rd(f/'request.json');res=rd(f/'response.json')
  verify_request(req,reqs[i],by[i]['prompt_ids'])
  assert res['tokens']==r['raw_tokens'] and res['content'].strip()==r['text'].strip()
  if r['repeat']:
   assert out[i]['text']==r['text'] and out[i]['raw_tokens']==r['raw_tokens'];continue
  assert i not in out;out[i]=r
 assert set(out)==set(by) and len(files)==126
 nf4=rd(D/'i59-primary-direct-v1/paired-result.json','d593724fb03b28ee6f58632950ae6e3a9a6a108f80c6cafcb6de1f6a18f035ae')
 assert nf4['prior_files']==prior and len(nf4['files'])==126 and all(sha(R/n)==h for n,h in nf4['files'].items())
 oldnf={r['id']:r for r in nf4['rows']};assert set(oldnf)==set(by)
 for r in rows:
  i=r['id'];assert r['primary_fusion']==old[i]['text'] and all(oldnf[i][k]==r[k] for k in ('teacher','fusion','primary_fusion','reference','direction','role'))
  r['nf4_direct']=oldnf[i]['primary_direct'];r['nf4_direct_finish']=oldnf[i]['primary_direct_finish']
  r['primary_direct']=out[i]['text'];r['primary_direct_finish']=out[i]['finish']
 metric=CHRF(word_order=2);scores={}
 for role in ('held','retention'):
  scores[role]={}
  for d in ('zh-my','my-zh'):
   rs=[r for r in rows if r['role']==role and r['direction']==d];assert len(rs)==(12 if role=='held' else 8)
   scores[role][d]={k:metric.corpus_score([r[k] for r in rs],[[r['reference'] for r in rs]]).score for k in ('teacher','fusion','primary_fusion','nf4_direct','primary_direct')}
 p=O/'paired-result.json'
 with p.open('x') as f:json.dump(dict(status='ACTUAL_I64_FIXED40_PENDING_SEMANTIC_GATE',rows=rows,files=files,prior_files=prior,nf4_files=nf4['files'],nf4_paired_sha256=sha(D/'i59-primary-direct-v1/paired-result.json'),scores=scores,metrics=e['metrics'],eval_sha256=c['result_sha256'],export_sha256=sha(O/'export-result.json'),limits='Historical TRAIN, exact matched I59 NF4 comparison and fixed pre-output roles and named facts. Stored candidate kept in primary_direct field for existing gate compatibility. No independent qualification. Automatic score not admission; all40 source and collateral review required.'),f,ensure_ascii=False,sort_keys=True,allow_nan=False)
 print('PAIRED',sha(p),len(files),len(prior),json.dumps(scores),flush=True)
if __name__=='__main__':main()
