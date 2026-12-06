"""I53: fixed reviewed concept subset and actual paired baseline, no optimizer."""
import pathlib as P,json,hashlib,unicodedata as U,sys,collections,importlib.util
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=D/'i53-composition-baseline-v1';RUN=R/'r32-i53-composition-baseline-v1'
MODEL='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
TEACHER='5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619'
# Fixed before any new model output, two of three fit per direction/family, all held.
FIT={'delivery':['zh-my-001439','zh-my-000033','my-zh-001833','my-zh-001529'],'contract':['zh-my-001336','zh-my-001328','my-zh-001390','my-zh-001441'],'repair':['zh-my-001437','zh-my-000004','my-zh-000488','my-zh-000192']}
def sha(b):return hashlib.sha256(b).hexdigest()
def rd(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return json.loads(b)
def lines(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return list(map(json.loads,b.splitlines()))
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def grams(s):
 s=''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
 return {s[i:i+3] for i in range(len(s)-2)} or {s}
def near(g,gs):return max((len(g&q)/len(g|q) for q in gs),default=0)
def token_distance(a,b):
 return abs(a['response_start']-b['response_start'])+abs((len(a['input_ids'])-a['response_start'])-(len(b['input_ids'])-b['response_start']))
def prepare():
 tr=lines(F/'train-lineage.jsonl','81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018');by={r['id']:r for r in tr};assert len(by)==2000
 dev=lines(F/'dev-lineage.jsonl','d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0')
 nat=rd(R/'r31-k64-small-v1/flores-zhmy200.json','2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')['rows']
 group=rd(D/'i53-concept-groups-v1/result.json','5b4e8716cb5e0a1f9f09b3baecb473974e582cf5a065a7050741e7383a6cef75')
 prior=rd(D/'i52-neural-gap-v1/result.json','1c35728430a85d15d99ede14a6f7ed78df1fb72c39452e42185e37e129279de2')
 prot=dev+nat+group['rows']+prior['rows'];seen=set()
 for n,h in group['prior_pins'].items():
  p=R/n;b=p.read_bytes();assert sha(b)==h,p
  if p.suffix=='.jsonl':
   rs=list(map(json.loads,b.splitlines()))
   if p.name=='runs.jsonl':seen.update(r['id'].split(':')[0] for r in rs)
   else:prot.extend(rs)
  else:
   x=json.loads(b);prot.extend(x.get('rows',[]) if isinstance(x,dict) else [])
 prot.extend(by[i] for i in seen if i in by)
 blocked={r[k] for r in prot if isinstance(r,dict) for k in ('id','article','group','source_id') if isinstance(r.get(k),str)}|seen
 gs=[grams(r['source']) for r in prot if isinstance(r,dict) and r.get('source')]
 spec=importlib.util.spec_from_file_location('groups',D/'i53-concept-groups.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 import re
 def has_concept(r):
  # Exclude even one-sided source lexical matches for ordinary comparison.
  return any(re.search(v[0 if r['direction']=='zh-my' else 1],r['source']) for v in m.PAT.values())
 rows=[];meta=[];matches=[]
 def add(r,role,family,matched=None):
  assert sha(r['source'].encode())==r['source_sha256'] and sha(r['target'].encode())==r['target_sha256']
  assert len(r['input_ids'])<=512 and r['input_ids'][-1]==120025
  rows.append(dict(id=r['id'],direction=r['direction'],source=r['source'],reference=r['target'],prompt_ids=r['input_ids'][:r['response_start']]))
  meta.append(dict(id=r['id'],article=r['article'],direction=r['direction'],domain=r['domain'],family=family,role=role,source=r['source'],target=r['target'],source_sha256=r['source_sha256'],target_sha256=r['target_sha256'],input_ids=r['input_ids'],response_start=r['response_start'],review_kind=r['review_evidence']['kind'],target_origin=r['teacher'],matched=matched))
 for r in group['rows']:
  f=r['family'];i=r['id']
  if f not in FIT:continue
  if r['proposed_role']=='held' or i.removeprefix('gemini-scale01-') in FIT[f]:add(by[i],r['proposed_role'],f)
 assert collections.Counter((r['family'],r['direction'],r['role']) for r in meta)=={(f,d,s):2 for f in FIT for d in ('zh-my','my-zh') for s in ('fit','held')}
 def choose(a,role):
  pool=sorted((r for r in tr if r['direction']==a['direction'] and r['domain']==a['domain'] and not has_concept(r) and r['review_evidence']['kind'] in ('PRIOR_STRICT_SEMANTIC_SCREEN_CORROBORATED','STRONG_MULTI_TEACHER_LOW_RISK','STRONG_MULTI_TEACHER_LOGIC_GUARDED')),key=lambda r:(token_distance(a,r),sha(('I53-'+role+':'+r['source_sha256']).encode())))
  for r in pool:
   if r['id'] in blocked or r['article'] in blocked or not 0<r['response_start']<=350:continue
   g=grams(r['source']);j=near(g,gs)
   if j>=.8:continue
   blocked.update((r['id'],r['article']));gs.append(g);add(r,role,'ordinary',a['id'])
   matches.append(dict(role=role,anchor=a['id'],candidate=r['id'],token_distance=token_distance(a,r),max_prior_trigram=j));return
  raise AssertionError((a['id'],role,'insufficient matched ordinary rows'))
 for r in list(meta):
  if r['role']=='fit':choose(by[r['id']],'control_fit')
  elif r['role']=='held':choose(by[r['id']],'retention')
 assert len(rows)==48 and len({r['article'] for r in meta})==48
 O.mkdir(mode=0o700);dump(O/'panel.json',dict(rows=rows,status='I53_FROZEN_PROSPECTIVE_BASELINE_ONLY'))
 dump(O/'roles.json',dict(rows=meta,panel_sha256=sha((O/'panel.json').read_bytes()),matches=matches,limits='24 concept rows with scoped source review and 24 ordinary matched rows pending source review. Historical TRAIN only; held/retention isolated in prospective experiment, not independent. Role frozen before fresh output; no automatic training. Match direction/domain then prompt/target token L1.'))
 print('PANEL',sha((O/'panel.json').read_bytes()),sha((O/'roles.json').read_bytes()),len(rows))
def raw(root,r,prompt,model,files):
 assert r['model_sha256']==model
 f=root/r['request_directory']
 for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
  p=f/n;assert sha(p.read_bytes())==r[k],p;files[str(p.relative_to(R))]=r[k]
 a=rd(f/'request.json');b=rd(f/'response.json')
 assert a['prompt']==prompt and a['temperature']==0 and a['top_k']==1 and b['tokens']==r['raw_tokens'] and b['content'].strip()==r['text'].strip()
 return a
def analyze():
 p=rd(O/'panel.json');roles=rd(O/'roles.json');assert roles['panel_sha256']==sha((O/'panel.json').read_bytes())
 c=rd(RUN/'complete.json');e=rd(RUN/'result.json',c['result_sha256']);assert c['requests']==50 and e['rows']==48
 by={r['id']:r for r in p['rows']};files={};t={};f={}
 for j in sorted(R.glob('r31-wave01-k128-b*/K128_Q4/runs.jsonl')):
  for r in lines(j):
   if r['repeat'] or r['id'] not in by:continue
   assert r['id'] not in t;t[r['id']]=(r,raw(j.parent,r,by[r['id']]['prompt_ids'],TEACHER,files))
 j=RUN/'fusion/runs.jsonl';assert sha(j.read_bytes())==e['metrics']['fusion']['journal_sha256']
 for r in lines(j):
  req=raw(j.parent,r,by[r['id']]['prompt_ids'],MODEL,files)
  if r['repeat']:
   assert f[r['id']]['raw_tokens']==r['raw_tokens'] and f[r['id']]['text']==r['text'];continue
  assert r['id'] not in f and req==t[r['id']][1];f[r['id']]=r
 assert set(by)==set(t)==set(f) and len(files)==294
 for r in roles['rows']:
  a=t[r['id']][0];b=f[r['id']];r.update(teacher=a['text'],fusion=b['text'],teacher_finish=a['finish'],fusion_finish=b['finish'])
 dump(O/'result.json',dict(rows=roles['rows'],files=files,eval_result_sha256=c['result_sha256'],status='ACTUAL_BASELINE_PENDING_SCOPED_REVIEW_NO_TRAINING'))
 print('RESULT',sha((O/'result.json').read_bytes()),len(files),len(f))
if __name__=='__main__':{'prepare':prepare,'analyze':analyze}[sys.argv[1]]()
