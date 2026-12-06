"""I56 factorial deployment evidence, using all fixed I52 research rows."""
import pathlib as P,hashlib,json,sys,collections
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';O=D/'i56-primary-transfer-v1';RUN=R/'r32-i56-primary-transfer-v1'
ARMS=('robust_mp','primary_mp','primary_fusion')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,p
 return json.loads(p.read_text())
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def main():
 from sacrebleu.metrics import CHRF
 panel=rd(O/'panel.json');base=rd(D/'i52-neural-gap-v1/result.json','1c35728430a85d15d99ede14a6f7ed78df1fb72c39452e42185e37e129279de2')
 assert panel['rows']==rd(D/'i52-neural-gap-v1/panel.json','990a62a594dcf3a861ff40196192fbf01cf89989df5640e17a0a631244e2c298')['rows']
 by={r['id']:r for r in panel['rows']};assert len(by)==32
 rows=base['rows'];assert {r['id'] for r in rows}==set(by)
 assert all(sha(R/n)==h for n,h in base['files'].items()) and len(base['files'])==198
 ep=rd(O/'eval-plan.json');assert ep['panel_sha256']==sha(O/'panel.json') and ep['rows']==32 and ep['max_requests']==102
 c=rd(RUN/'complete.json');e=rd(RUN/'result.json',c['result_sha256']);assert c['requests']==102 and e['rows']==32
 models={'robust_mp':'de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d'}
 for arm in ARMS[1:]:
  q=rd(O/(arm+'-receipt.json'));assert q['status']=='ACTUAL_EXACT_PRIMARY_MASK_TRANSFER' and q['routed_tensors']==235 and q['unchanged_tensors']==531
  models[arm]=q['model_sha256']
 assert {m['name']:m['sha256'] for m in ep['models']}==models
 files={};requests={};out={}
 for arm in ARMS:
  j=RUN/arm/'runs.jsonl';assert sha(j)==e['metrics'][arm]['journal_sha256'];out[arm]={}
  for line in j.read_text().splitlines():
   r=json.loads(line);i=r['id'];assert i in by and r['model_sha256']==models[arm]
   f=j.parent/r['request_directory']
   for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
    q=f/n;assert sha(q)==r[k],q;files[str(q.relative_to(R))]=r[k]
   a=rd(f/'request.json');b=rd(f/'response.json');assert a['prompt']==by[i]['prompt_ids'] and b['tokens']==r['raw_tokens'] and b['content'].strip()==r['text'].strip()
   if i in requests:assert a==requests[i]
   else:requests[i]=a
   if r['repeat']:
    assert out[arm][i]['raw_tokens']==r['raw_tokens'] and out[arm][i]['text']==r['text'];continue
   assert i not in out[arm];out[arm][i]=r
  assert set(out[arm])==set(by)
 assert len(files)==306
 j=R/'r32-i52-neural-gap-v1/fusion/runs.jsonl';old={r['id']:r for r in map(json.loads,j.read_text().splitlines()) if not r['repeat']}
 for r in rows:
  i=r['id'];f=j.parent/old[i]['request_directory']/'request.json'
  assert base['files'][str(f.relative_to(R))]==sha(f) and rd(f)==requests[i] and old[i]['text']==r['fusion']
  for arm in ARMS:r[arm]=out[arm][i]['text'];r[arm+'_finish']=out[arm][i]['finish']
  r.pop('prompt_ids',None)
 metric=CHRF(word_order=2);scores={}
 for d in ('zh-my','my-zh'):
  rs=[r for r in rows if r['direction']==d];assert len(rs)==16
  scores[d]={k:metric.corpus_score([r[k] for r in rs],[[r['reference'] for r in rs]]).score for k in ('teacher','fusion')+ARMS}
  scores[d]['mask_base_delta']=scores[d]['primary_mp']-scores[d]['robust_mp']
  scores[d]['mask_trained_delta']=scores[d]['primary_fusion']-scores[d]['fusion']
  scores[d]['interaction']=scores[d]['mask_trained_delta']-scores[d]['mask_base_delta']
 dump(O/'paired-result.json',dict(status='ACTUAL_FACTORIAL_FREE_GENERATION_PENDING_SOURCE_REVIEW',rows=rows,files=files,prior_files=base['files'],metrics=e['metrics'],scores=scores,eval_sha256=c['result_sha256'],limits='Exposed fixed I52 historical TRAIN panel, no new training or mask search; factorial estimates descriptive, quality and collateral require source-grounded review, no native200 admission or promotion.'))
 print('RESULT',sha(O/'paired-result.json'),len(files),json.dumps(scores),flush=True)
if __name__=='__main__':main()
