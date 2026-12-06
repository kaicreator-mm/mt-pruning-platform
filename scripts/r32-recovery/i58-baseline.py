"""I58 exact prospective baseline; no training, no role changes."""
import pathlib as P,json,hashlib,sys,collections
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';O=D/'i58-primary-cohort-v1';RUN=R/'r32-i58-primary-baseline-v1'
MODELS={'fusion':'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170','primary_fusion':'14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'}
TEACHER='5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,p
 return json.loads(p.read_text())
def raw(j,r,prompt,model,files):
 assert r['model_sha256']==model
 f=j.parent/r['request_directory']
 for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
  p=f/n;assert sha(p)==r[k],p;files[str(p.relative_to(R))]=r[k]
 a=rd(f/'request.json');b=rd(f/'response.json');assert a['prompt']==prompt and a['temperature']==0 and a['top_k']==1 and b['tokens']==r['raw_tokens'] and b['content'].strip()==r['text'].strip()
 return a
def main():
 from sacrebleu.metrics import CHRF
 cohort=rd(O/'cohort.json','0228deacaa3e958aad9f7d9751a62f523053716278c550e395578cc08c1329fb')
 p=rd(O/'panel.json','93404afad0ea9cf1949691fa1b32b9e1b8077d5a2309c24875d929bb165e1c2b')
 by={r['id']:r for r in p['rows']};rows=[r for r in cohort['rows'] if r['role'] in ('held','retention')]
 assert len(by)==len(rows)==40 and set(by)=={r['id'] for r in rows}
 assert all(sha(R/n)==h for n,h in cohort['prior_pins'].items())
 ep=rd(O/'eval-plan.json');assert ep['panel_sha256']==sha(O/'panel.json') and ep['rows']==40 and ep['max_requests']==84
 assert {m['name']:m['sha256'] for m in ep['models']}==MODELS
 c=rd(RUN/'complete.json');e=rd(RUN/'result.json',c['result_sha256']);assert c['requests']==84 and e['rows']==40
 files={};t={};requests={};out={}
 for j in sorted(R.glob('r31-wave01-k128-b*/K128_Q4/runs.jsonl')):
  for r in map(json.loads,j.read_text().splitlines()):
   i=r['id']
   if r['repeat'] or i not in by:continue
   assert i not in t;requests[i]=raw(j,r,by[i]['prompt_ids'],TEACHER,files);t[i]=r
 assert set(t)==set(by)
 for arm,model in MODELS.items():
  j=RUN/arm/'runs.jsonl';assert sha(j)==e['metrics'][arm]['journal_sha256'];out[arm]={}
  for r in map(json.loads,j.read_text().splitlines()):
   i=r['id'];assert i in by and raw(j,r,by[i]['prompt_ids'],model,files)==requests[i]
   if r['repeat']:
    assert out[arm][i]['raw_tokens']==r['raw_tokens'] and out[arm][i]['text']==r['text'];continue
   assert i not in out[arm];out[arm][i]=r
  assert set(out[arm])==set(by)
 assert len(files)==372
 for r in rows:
  i=r['id'];r['reference']=r.pop('target');r['target_origin']=r.pop('teacher');r.pop('input_ids')
  for k,q in [('teacher',t[i])]+[(k,o[i]) for k,o in out.items()]:r[k]=q['text'];r[k+'_finish']=q['finish']
 metric=CHRF(word_order=2);scores={}
 for role in ('held','retention'):
  scores[role]={}
  for d in ('zh-my','my-zh'):
   rs=[r for r in rows if r['role']==role and r['direction']==d];assert len(rs)==(12 if role=='held' else 8)
   scores[role][d]={k:metric.corpus_score([r[k] for r in rs],[[r['reference'] for r in rs]]).score for k in ('teacher',*MODELS)}
 q=O/'baseline-result.json'
 with q.open('x') as f:json.dump(dict(status='ACTUAL_PROSPECTIVE_BASELINE_PENDING_SEMANTIC_ADMISSION',rows=rows,files=files,scores=scores,metrics=e['metrics'],eval_sha256=c['result_sha256'],limits='Historical exposed TRAIN, fixed roles prior to candidate outputs; exact requests match actual historical K128, no training or independent qualification. Target and source facts must be reviewed, no role reassignment.'),f,ensure_ascii=False,sort_keys=True,allow_nan=False)
 print('RESULT',sha(q),len(files),json.dumps(scores),flush=True)
if __name__=='__main__':main()
