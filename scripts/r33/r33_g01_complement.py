"""R33 first real translation screen, existing fixed40 + source-separated dev32.
No native200 or formal quality claim. Freeze dev32 based only on data metadata.
"""
import collections as C,hashlib,json,pathlib as P,sys
import r33_evidence_import as base
import r33_c01_complement as c
R=base.R;D=base.D;O=c.T/'physical';W=D/'i58-primary-cohort-v1'
RUNS={'fixed':R/'r33-c01-fixed40-v1','dev':R/'r33-c01-dev32-v1'}
def prepare():
 res=base.js(c.T/'result.json','3df5dc6677f84bc193ec169b535023f47f265ee373736d1681d43978edda2ddd');assert res['admitted']
 rec=base.js(O/'receipt.json');assert rec['source_result_sha256']==base.sha(c.T/'result.json') and rec['mask_sha256']==res['mask_sha256']
 assert base.sha(O/'k64-q4mp.gguf')==rec['model_sha256']
 rows,_=base.dataset();old=base.js(D/'ngram-fusion-structure-v1/plan.json',base.PINS['plan'])
 exclude={x['id'] for x in old['rows']}|{x['id'] for x in base.js(W/'panel.json','93404afad0ea9cf1949691fa1b32b9e1b8077d5a2309c24875d929bb165e1c2b')['rows']}
 chosen=[];seen=set();categories=['quantity_identifier','term_entity_domain','logic','ordinary']
 for direction in ('zh-my','my-zh'):
  pool=sorted([x for x in rows.values() if x['split']=='dev' and x['direction']==direction and x['id'] not in exclude],key=lambda x:hashlib.sha256(('r33-c01-dev32-v1:'+x['id']).encode()).hexdigest())
  for cat in categories:
   z=[]
   for x in pool:
    if x['article'] in seen:continue
    risk=x['review_evidence'].get('risk',[])
    if cat=='ordinary':
     if set(risk)&set(categories[:3]):continue
    elif cat not in risk:continue
    z.append(x);seen.add(x['article'])
    if len(z)==4:break
   assert len(z)==4,(direction,cat,len(z))
   for x in z:
    chosen.append(dict(id=x['id'],direction=direction,source=x['source'],reference=x['target'],prompt_ids=x['input_ids'][:x['response_start']],group=x['article'],category=cat,source_sha256=x['source_sha256'],target_sha256=x['target_sha256']))
 assert len(chosen)==32 and len(seen)==32 and not exclude&{x['id'] for x in chosen}
 print('DEV_PANEL',base.dump(O/'dev-panel.json',dict(status='R33_C01_SOURCE_SEPARATE_HISTORICAL_DEV32',rows=chosen,limits='Fixed by source metadata and hash order, no evaluation outputs consumed; outside C01 fitting/holdout/outcome paths but historical dev may have prior exposure. No training or formal qualification.')),flush=True)
def read_run(plan_path,run):
 plan=base.js(plan_path);assert base.sha(P.Path(plan['panel']))==plan['panel_sha256'];rows=base.js(P.Path(plan['panel']))['rows'];by={x['id']:x for x in rows}
 complete=base.js(run/'complete.json');result=base.js(run/'result.json',complete['result_sha256']);assert result['rows']==len(rows) and complete['requests']==plan['max_requests']
 files={};out={}
 for arm in plan['models']:
  name=arm['name'];j=run/name/'runs.jsonl';assert base.sha(j)==result['metrics'][name]['journal_sha256']
  a={}
  for r in map(json.loads,j.open()):
   i=r['id'];assert i in by and r['model_sha256']==arm['sha256']
   p=j.parent/r['request_directory']
   for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
    f=p/n;assert base.sha(f)==r[k];files[str(f.relative_to(R))]=r[k]
   req=base.js(p/'request.json');resp=base.js(p/'response.json')
   assert req['prompt']==by[i]['prompt_ids'] and req['temperature']==0 and req['top_k']==1
   assert resp['tokens']==r['raw_tokens'] and resp['content'].strip()==r['text'].strip()
   if r['repeat']:assert a[i]['text']==r['text'] and a[i]['raw_tokens']==r['raw_tokens'];continue
   assert i not in a;a[i]=r
  assert set(a)==set(by);out[name]=a
 return rows,out,result['metrics'],files
def analyze():
 from sacrebleu.metrics import CHRF
 fixed,fo,fm,ff=read_run(O/'fixed-eval-plan.json',RUNS['fixed']);dev,do,dm,df=read_run(O/'dev-eval-plan.json',RUNS['dev'])
 old=base.js(W/'baseline-result.json','78cfaf53367ea09a5fb27a1e4b93a211df33b7c28fa923d53712e0ee3efc4f9e')
 assert len(old['files'])==372 and all(base.sha(R/n)==h for n,h in old['files'].items())
 v=base.js(W/'baseline-verdicts.json','48eb7350778d465fb63a15787b4cdb394a2d9d17d1150fdd278948a98860e5b6')
 by={x['id']:x for x in old['rows']};ver={x['id']:x for x in v['rows']}
 assert set(by)==set(ver)=={x['id'] for x in fixed}
 frows=[]
 for p in fixed:
  i=p['id'];a=by[i];assert a['source']==p['source'] and a['reference']==p['reference']
  q=fo['candidate'][i];frows.append(dict(id=i,direction=a['direction'],role=ver[i]['role'],source=p['source'],reference=p['reference'],fusion=a['fusion'],primary_fusion=a['primary_fusion'],candidate=q['text'],candidate_finish=q['finish'],fact=ver[i]['fact'],baseline_verdict=ver[i]))
 drows=[]
 for p in dev:
  i=p['id'];drows.append(dict(p,**{name:out[i]['text'] for name,out in do.items()},finishes={name:out[i]['finish'] for name,out in do.items()}))
 ch=CHRF(word_order=2);scores={}
 for name,rows in [('fixed',frows),('dev',drows)]:
  for direction in ('zh-my','my-zh'):
   for role in (('held','retention') if name=='fixed' else ('all',)):
    z=[x for x in rows if x['direction']==direction and (role=='all' or x['role']==role)]
    scores[name+'/'+direction+'/'+role]={a:ch.corpus_score([x[a] for x in z],[[x['reference'] for x in z]]).score for a in ('fusion','primary_fusion','candidate')}
 print('RESULT',base.dump(O/'paired-result.json',dict(status='ACTUAL_R33_C01_FIXED40_DEV32_PENDING_SOURCE_REVIEW',fixed_rows=frows,dev_rows=drows,scores=scores,metrics={'fixed':fm,'dev':dm},files={**ff,**df},prior_files=old['files'],limits='Actual greedy free generation; fixed40 exposed, dev32 outside local screen but historical dev. Scores and performance do not grant semantic admission. Review facts and collateral on both directions before native200.')),json.dumps(scores),flush=True)
if __name__=='__main__':{'prepare':prepare,'analyze':analyze}[sys.argv[1]]()
