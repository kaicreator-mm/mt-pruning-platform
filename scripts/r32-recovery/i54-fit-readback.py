"""I54 terminal follow-up: fit-only actual generation, no new optimizer or held tuning."""
import pathlib as P,hashlib,json,sys,collections
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=D/'i54-functional-composition-v1';O=W/'fit-readback-v1';RUN=R/'r32-i54-fit-readback-v1'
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
def prepare():
 p=rd(W/'train.json','8138e8cce39314ffbfe7d3f0c79f515e22a7760270e00f5fdde6c9140a15eaea')
 g=rd(W/'semantic-gate.json','de16d22eab6b1d4f7fddc54eca3ec2317636b95bffe8b78bdae9974d2e39531e')
 assert not g['admitted'] and all(sum(a['held_recovered'].values())==0 for a in g['arms'].values())
 rows=[r for r in p['rows'] if r['role'] in ('precision_fit','ordinary_fit')]
 assert len(rows)==8 and len({r['article'] for r in rows})==8
 O.mkdir(mode=0o700);dump(O/'panel.json',dict(status='FIT_ONLY_POST_FAILURE_DIAGNOSTIC',rows=[dict(id=r['id'],direction=r['direction'],source=r['source'],reference=r['target'],prompt_ids=r['input_ids'][:r['response_start']]) for r in rows]))
 print('PANEL',sha(O/'panel.json'))
def analyze():
 p=rd(W/'train.json','8138e8cce39314ffbfe7d3f0c79f515e22a7760270e00f5fdde6c9140a15eaea');panel=rd(O/'panel.json')
 ep=rd(O/'eval-plan.json');assert ep['panel_sha256']==sha(O/'panel.json') and ep['rows']==8 and ep['max_requests']==20
 c=rd(RUN/'complete.json');e=rd(RUN/'result.json',c['result_sha256']);assert c['requests']==20 and e['rows']==8
 rows={r['id']:r for r in p['rows'] if r['role'] in ('precision_fit','ordinary_fit')};assert set(rows)=={r['id'] for r in panel['rows']}
 files={};requests={};out={}
 for arm in ('precision','ordinary'):
  x=rd(W/arm/'export-result.json');assert [m['sha256'] for m in ep['models'] if m['name']==arm]==[x['output_sha256']]
  j=RUN/arm/'runs.jsonl';assert sha(j)==e['metrics'][arm]['journal_sha256'];out[arm]={}
  for line in j.read_text().splitlines():
   r=json.loads(line);i=r['id'];assert i in rows and r['model_sha256']==x['output_sha256'];f=j.parent/r['request_directory']
   for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
    q=f/n;assert sha(q)==r[k];files[str(q.relative_to(R))]=r[k]
   a=rd(f/'request.json');b=rd(f/'response.json');xrow=rows[i]
   assert a['prompt']==xrow['input_ids'][:xrow['response_start']] and a['temperature']==0 and a['top_k']==1 and b['tokens']==r['raw_tokens'] and b['content'].strip()==r['text'].strip()
   if i in requests:assert a==requests[i]
   else:requests[i]=a
   if r['repeat']:
    assert out[arm][i]['raw_tokens']==r['raw_tokens'] and out[arm][i]['text']==r['text'];continue
   assert i not in out[arm];out[arm][i]=r
  assert set(out[arm])==set(rows)
 assert len(files)==60
 for i,r in rows.items():
  n=r['baseline_origin'];j=R/('r32-'+n)/'fusion/runs.jsonl';oldid=i+(':raw' if n.startswith('i50') else '')
  rr=[json.loads(s) for s in j.read_text().splitlines()];rr=[a for a in rr if a['id']==oldid and not a['repeat']];assert len(rr)==1
  f=j.parent/rr[0]['request_directory']/'request.json';assert p['files'][str(f.relative_to(R))]==sha(f) and rd(f)==requests[i] and rr[0]['text']==r['fusion']
  for arm in out:r[arm]=out[arm][i]['text'];r[arm+'_finish']=out[arm][i]['finish']
  r.pop('input_ids',None)
 dump(O/'result.json',dict(status='ACTUAL_FIT_ONLY_DIAGNOSTIC_NOT_QUALITY',rows=list(rows.values()),files=files,eval_result_sha256=c['result_sha256'],metrics=e['metrics'],limits='Exposed training rows only; diagnose actual deployment learning vs no held transfer. Neither arm eligible for native200 or promotion; no retuning.'))
 print('RESULT',sha(O/'result.json'),len(files))
if __name__=='__main__':{'prepare':prepare,'analyze':analyze}[sys.argv[1]]()
