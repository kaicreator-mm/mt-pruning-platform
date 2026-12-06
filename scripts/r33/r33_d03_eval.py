"""D03 evaluation preparation/readback. Reuse exact prior baseline requests,
evaluate both physical arms on fixed40/dev32; prospective withheld gap10
includes both anchors. No automatic semantic promotion."""
import collections as C,hashlib,json,pathlib as P,sys,unicodedata as U
import r33_evidence_import as base
R=base.R;D=base.D;O=R/'r33-evidence-v1/d03-fact-distill-v1';E=R/'r33-evidence-v1/e02-common-gap-v1';C01=R/'r33-evidence-v1/c01-complement-v1/physical'
PLAN='9a4f28ae04b32674e2a163af0ff04ac1858794e09128da7022ae92138b88da1e'
PRIOR='b0f2aac4e36c0bdf2f28af56700db0a7673bcb6b65017dd45526ef35db1dd0b3'
FIXED='f0f24fc0fa676eb5ac60349c7701d96deb57455d37c0b607348f1259491ce23f'
DEV='6bbd62efff6e3af0056910cc0599cd9ff7116c7a36716e2ff01231b05d3b0d4b'
NAMES={'fixed':'r33-d03-fixed40-v1','dev':'r33-d03-dev32-v1','gap':'r33-d03-gap10-v1'}
PH='14cc4dd490da88962e37d6dedce98a51ccc2d66fce17d5ad250e0a7fa5bf520e'
def source_isolation(train,panels):
 ids={x['id'] for x in train};src={base.canon(x['source']) for x in train};groups={x['article'] for x in train}
 assert len(ids)==len(src)==len(groups)==len(train)
 for panel in panels:
  assert len(panel)==len({x['id'] for x in panel})
  assert not ids&{x['id'] for x in panel}
  assert not src&{base.canon(x['source']) for x in panel}
  assert not groups&{x.get('group',x.get('article')) for x in panel}
def prepare_gap():
 from transformers import AutoTokenizer
 p=base.js(O/'training-plan.json',PLAN);review=base.js(E/'supplement-review.json',p['supplement_review_sha256'])
 token=base.js(O/'supplement-tokenization.json','206c6cf8156404c1d647f1cd15701e8b564ea2de1faf1062ccc2b20c59fdca58')
 assert base.sha(E/'supplement.jsonl')==base.js(E/'supplement-check.json',p['supplement_check_sha256'])['sha256']
 by={x['id']:x for x in base.jl(E/'supplement.jsonl')};sv={x['id']:x for x in review['rows']}
 tdir=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06'
 assert base.sha(tdir/'tokenizer.json')=='ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7'
 assert base.sha(tdir/'tokenizer_config.json')=='3b5adc69f617f4999e636a53f0024aaded19d0b1830d2c8b4ac43b7af044fd7f'
 tok=AutoTokenizer.from_pretrained(str(tdir),local_files_only=True,trust_remote_code=False);assert tok.eos_token_id==120025
 corpus=P.Path.home()/'mt-pruning-platform/mtpruning/corpus.py';assert base.sha(corpus)=='5d536eaa8cd5e1a1b6798dbc89469349033ede228b083f88ef0bbd95b1c3d183'
 sys.path.insert(0,str(corpus.parent.parent));from mtpruning.corpus import build_prompt
 rows=[]
 for x in token['admitted']:
  if x['selected']:continue
  a=by[x['id']];v=sv[x['id']];assert v['verdict']=='P_SCOPED_FACT' and not v['selected'] and a['role']=='PROVISIONAL_TRAIN_ONLY_NOT_ADMITTED'
  target=v['target_override'] or a['target'];assert base.textsha(a['source'])==x['source_sha256'] and base.textsha(target)==x['target_sha256']
  sl,tl=a['direction'].split('-');prompt,_=build_prompt(sl,tl,a['source'])
  ids=tok.apply_chat_template([dict(role='user',content=prompt)],add_generation_prompt=True,return_dict=True,return_tensors='pt')['input_ids'][0].tolist()
  assert 0<len(ids)<=512
  rows.append(dict(id=a['id'],direction=a['direction'],group=a['article'],category=a['category'],source=a['source'],reference=target,prompt_ids=ids,fact=a['fact'],source_sha256=x['source_sha256'],target_sha256=x['target_sha256']))
 assert len(rows)==10 and len({x['group'] for x in rows})==10 and len(set((x['direction'],x['category']) for x in rows))==10
 fixed=base.js(P.Path(base.js(C01/'fixed-eval-plan.json',FIXED)['panel']));dev=base.js(P.Path(base.js(C01/'dev-eval-plan.json',DEV)['panel']))
 source_isolation(p['rows'],[fixed['rows'],dev['rows'],rows])
 print('GAP_PANEL',base.dump(O/'gap-panel.json',dict(status='D03_PROSPECTIVE_WITHHELD_SUPPLEMENT10_SCOPED',rows=rows,training_plan_sha256=PLAN,limits='Ten already authored, reviewed but never selected into this optimizer pilot. Same concept families, different sources; assistant-authored targets, not independent/native gold. No threshold tuning or training on these rows.')),flush=True)
def make_plans(pin):
 p=base.js(O/'export-complete.json',pin);assert p['status']=='ACTUAL_D03_PAIRED_PHYSICAL_EXPORT'
 train=base.js(O/'training-complete.json',p['training_complete_sha256']);assert train['plan_sha256']==PLAN
 q=base.js(C01/'dev-eval-plan.json',DEV);f=base.js(C01/'fixed-eval-plan.json',FIXED)
 profiles={x['name']:x for x in q['models']};a=profiles['fusion'];assert a['sha256']==base.PINS['fusion'] and profiles['primary_fusion']['sha256']==PH
 assert all(a[k]==profiles['primary_fusion'][k]==f['models'][0][k] for k in a if k not in ('name','path','sha256'))
 models=[]
 for arm in ('ce','fact'):
  rec=base.js(O/arm/'export-result.json',p['arms'][arm]);m=O/arm/'k64-q4mp.gguf'
  assert rec['status']=='ACTUAL_D03_PHYSICAL_EXPORT' and rec['arm']==arm and rec['training_complete_sha256']==p['training_complete_sha256']
  assert base.sha(m)==rec['model_sha256'] and m.stat().st_size==rec['model_bytes']==a['bytes']
  models.append(dict(a,name=arm,path=str(m),sha256=rec['model_sha256']))
 assert len({x['sha256'] for x in models}|{a['sha256']})==3
 gap=O/'gap-panel.json';g=base.js(gap);assert g['training_plan_sha256']==PLAN and len(g['rows'])==10
 for name,src,n,arms in [('fixed',f,40,models),('dev',q,32,models),('gap',q,10,[a,profiles['primary_fusion'],*models])]:
  x=dict(src,run_root=str(R/NAMES[name]),rows=n,models=arms,max_requests=(n+2)*len(arms),note='R33 D03 paired exact '+name+' panel; frozen native greedy; no promotion')
  if name=='gap':x.update(panel=str(gap),panel_sha256=base.sha(gap))
  assert base.sha(P.Path(x['panel']))==x['panel_sha256'] and not P.Path(x['run_root']).exists()
  print('PLAN',name,base.dump(O/(name+'-eval-plan.json'),x),flush=True)
def read_run(name):
 p=base.js(O/(name+'-eval-plan.json'));run=R/NAMES[name];assert str(run)==p['run_root']
 rows=base.js(P.Path(p['panel']),p['panel_sha256'])['rows'];by={x['id']:x for x in rows}
 c=base.js(run/'complete.json');r=base.js(run/'result.json',c['result_sha256']);assert c['requests']==p['max_requests'] and r['rows']==len(rows)
 out={};files={}
 for a in p['models']:
  arm=a['name'];root=run/arm;j=root/'runs.jsonl';assert base.sha(j)==r['metrics'][arm]['journal_sha256'];z={};repeats=0
  for x in base.jl(j):
   i=x['id'];assert i in by and x['model_sha256']==a['sha256'];q=root/x['request_directory']
   for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
    v=q/n;assert base.sha(v)==x[k];files[str(v.relative_to(R))]=x[k]
   req=base.js(q/'request.json');resp=base.js(q/'response.json')
   assert req['prompt']==by[i]['prompt_ids'] and req['temperature']==0 and req['top_k']==1 and resp['tokens']==x['raw_tokens'] and resp['content'].strip()==x['text'].strip()
   if x['repeat']:assert z[i]['raw_tokens']==x['raw_tokens'] and z[i]['text']==x['text'];repeats+=1;continue
   assert i not in z;z[i]=x
  assert set(z)==set(by) and repeats==2
  out[arm]=z
 return rows,out,r['metrics'],files
def analyze():
 from sacrebleu.metrics import CHRF
 old=base.js(C01/'paired-result.json',PRIOR)
 assert len(old['files'])==432 and len(old['prior_files'])==372
 prior_files={**old['files'],**old['prior_files']}
 assert all(base.sha(R/n)==h for n,h in prior_files.items())
 prior={name:{x['id']:x for x in old[name+'_rows']} for name in ('fixed','dev')}
 allrows={};metrics={};files={};scores={};ch=CHRF(word_order=2)
 for name in NAMES:
  rows,arms,m,f=read_run(name);metrics[name]=m;files.update(f);z=[]
  for x in rows:
   i=x['id'];a=dict(x)
   if name in prior:
    b=prior[name][i];assert b['source']==x['source'] and b['reference']==x['reference'] and b['direction']==x['direction']
    for arm in ('fusion','primary_fusion'):a[arm]=b[arm]
    if name=='fixed':a.update(role=b['role'],fact=b['fact'],baseline_verdict=b['baseline_verdict'])
   for arm,v in arms.items():a[arm]=v[i]['text']
   a['finishes']={arm:v[i]['finish'] for arm,v in arms.items()};z.append(a)
  allrows[name]=z
  for d in ('zh-my','my-zh'):
   for role in ('held','retention') if name=='fixed' else ('all',):
    v=[x for x in z if x['direction']==d and (role=='all' or x['role']==role)]
    scores[name+'/'+d+'/'+role]={a:ch.corpus_score([x[a] for x in v],[[x['reference'] for x in v]]).score for a in ('fusion','primary_fusion','ce','fact')}
 assert len(files)==600,(len(files),)
 print('PAIRED',base.dump(O/'paired-result.json',dict(status='ACTUAL_D03_PAIRED_OUTPUTS_PENDING_FACT_REVIEW',rows=allrows,metrics=metrics,scores=scores,files=files,prior_files=prior_files,limits='Actual greedy paired translation; fixed40/dev32 reused exact baselines; gap10 includes new matched anchors. No automatic semantic gate or promotion.')),json.dumps(scores),flush=True)
if __name__=='__main__':
 {'gap':prepare_gap,'plans':lambda:make_plans(sys.argv[2]),'analyze':analyze}[sys.argv[1]]()
