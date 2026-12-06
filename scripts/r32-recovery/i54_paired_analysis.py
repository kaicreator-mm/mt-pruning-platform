"""I54 held/free-generation raw evidence and semantic gate. No automatic labels."""
import pathlib as P,json,hashlib,sys,collections
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';W=D/'i54-functional-composition-v1';RUN=R/'r32-i54-held-retention-v1'
ARMS=('precision','ordinary');DIRS=('zh-my','my-zh')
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
def gate(rows,verdicts):
 """P/F/H for named facts; collateral=P only if preserved, H blocks admission."""
 assert len(rows)==20 and set(verdicts)=={r['id'] for r in rows}
 result={}
 for arm in ARMS:
  count={d:0 for d in DIRS};ret={d:0 for d in DIRS};unknown=0;collateral=0;length=0
  for r in rows:
   v=verdicts[r['id']][arm];assert set(v)=={'fact','collateral','note'}
   assert v['fact'] in ('P','F','H') and v['collateral'] in ('P','F','H') and v['note'].strip()
   if r[arm+'_finish']!='eos':length+=1
   if v['fact']=='H' or v['collateral']=='H':unknown+=1
   if v['collateral']!='P':collateral+=1
   if r['role']=='held':count[r['direction']]+=v['fact']=='P'
   elif r['role']=='retention':ret[r['direction']]+=v['fact']=='P'
   else:raise AssertionError(r['role'])
  safe=unknown==collateral==length==0 and all(ret[d]==6 for d in DIRS)
  result[arm]=dict(held_recovered=count,retention_pass=ret,unknown=unknown,collateral_nonpass=collateral,length=length,safe=safe)
 a,b=(result[k] for k in ARMS)
 # Both arms must beat Fusion's 0/8 scoped held facts; require precision transfer in both directions,
 # and a strict improvement over ordinary, without one direction losing or any retained fact loss.
 admitted=a['safe'] and b['safe'] and sum(b['held_recovered'].values())>=1 and all(a['held_recovered'][d]>=1 and a['held_recovered'][d]>=b['held_recovered'][d] for d in DIRS) and sum(a['held_recovered'].values())>sum(b['held_recovered'].values())
 return dict(status='SCOPED_SEMANTIC_GATE_PASS_NATIVE200_CONDITIONAL' if admitted else 'SCOPED_SEMANTIC_GATE_HOLD_NO_PROMOTION',admitted=admitted,arms=result)
def readback():
 from sacrebleu.metrics import CHRF
 plan=rd(W/'train.json','8138e8cce39314ffbfe7d3f0c79f515e22a7760270e00f5fdde6c9140a15eaea')
 p=rd(W/'panel.json','4f0ce89ffa1121f62aa89271a85c69ff7f43c206040af8176c1dd8c84545d7cb')
 ep=rd(W/'eval-plan.json');assert ep['panel_sha256']==sha(W/'panel.json') and ep['rows']==20 and ep['max_requests']==44
 c=rd(RUN/'complete.json');e=rd(RUN/'result.json',c['result_sha256']);assert c['requests']==44 and e['rows']==20
 by={r['id']:r for r in p['rows']};rows=[r for r in plan['rows'] if r['role'] in ('held','retention')]
 assert set(by)=={r['id'] for r in rows} and collections.Counter((r['role'],r['direction']) for r in rows)=={(k,d):n for k,n in [('held',4),('retention',6)] for d in DIRS}
 assert all(sha(R/n)==h for n,h in plan['files'].items())
 files={};out={};base={}
 for arm in ARMS:
  x=rd(W/arm/'export-result.json');assert x['status']=='ACTUAL_I54_MATCHED_ARM_EXPORT' and x['targets']==336 and x['untouched']==430
  assert [m['sha256'] for m in ep['models'] if m['name']==arm]==[x['output_sha256']]
  j=RUN/arm/'runs.jsonl';assert sha(j)==e['metrics'][arm]['journal_sha256']
  out[arm]={}
  for line in j.read_text().splitlines():
   r=json.loads(line);i=r['id'];assert i in by and r['model_sha256']==x['output_sha256']
   f=j.parent/r['request_directory']
   for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
    q=f/n;assert sha(q)==r[k],q;files[str(q.relative_to(R))]=r[k]
   a=rd(f/'request.json');b=rd(f/'response.json');assert a['prompt']==by[i]['prompt_ids'] and a['temperature']==0 and a['top_k']==1
   assert b['tokens']==r['raw_tokens'] and b['content'].strip()==r['text'].strip()
   if i in base:assert a==base[i]
   else:base[i]=a
   if r['repeat']:
    assert out[arm][i]['raw_tokens']==r['raw_tokens'] and out[arm][i]['text']==r['text'];continue
   assert i not in out[arm];out[arm][i]=r
  assert set(out[arm])==set(by)
 assert len(files)==132
 for r in rows:
  for arm in ARMS:
   a=out[arm][r['id']];r[arm]=a['text'];r[arm+'_finish']=a['finish']
  # Verify exact request equality against pinned original Fusion baseline.
  n=r['baseline_origin'];j=R/('r32-'+n)/'fusion/runs.jsonl'
  oldid=r['id']+(':raw' if n.startswith('i50') else '')
  rr=[json.loads(s) for s in j.read_text().splitlines()];rr=[a for a in rr if a['id']==oldid and not a['repeat']];assert len(rr)==1
  f=j.parent/rr[0]['request_directory']/'request.json';assert plan['files'][str(f.relative_to(R))]==sha(f) and rd(f)==base[r['id']]
  assert rr[0]['text']==r['fusion'] and rr[0]['finish']=='eos'
  r.pop('input_ids',None)
 metric=CHRF(word_order=2);scores={}
 for role in ('held','retention'):
  scores[role]={}
  for d in DIRS:
   rs=[r for r in rows if r['role']==role and r['direction']==d]
   scores[role][d]={k:metric.corpus_score([r[k] for r in rs],[[r['target'] for r in rs]]).score for k in ('teacher','fusion')+ARMS}
 result=dict(status='ACTUAL_MATCHED_FREE_OUTPUTS_PENDING_SOURCE_REVIEW',rows=rows,files=files,prior_files=plan['files'],metrics=e['metrics'],scores=scores,eval_result_sha256=c['result_sha256'],limits='20 exposed historical TRAIN sources, held only relative to I54; no independent evaluation. Both candidate request dictionaries and baseline match. Source facts/collateral adjudication required; chrF++ not admission.')
 dump(W/'paired-result.json',result)
 print('RESULT',sha(W/'paired-result.json'),len(files),json.dumps(scores))
def main():
 if sys.argv[1]=='readback':readback()
 elif sys.argv[1]=='gate':
  r=rd(W/'paired-result.json');v=rd(P.Path(sys.argv[2]));assert v['result_sha256']==sha(W/'paired-result.json')
  result=gate(r['rows'],v['verdicts']);result.update(result_sha256=sha(W/'paired-result.json'),verdict_sha256=sha(P.Path(sys.argv[2])),limits='Builder-scoped review only; any native200 evaluation conditional, no release.')
  dump(W/'semantic-gate.json',result);print(json.dumps(result))
 else:raise ValueError(sys.argv)
if __name__=='__main__':main()
