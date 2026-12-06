"""I52 prospective paired teacher/student evidence; source-only selection, no training."""
import pathlib as P,json,hashlib,unicodedata as U,sys,collections
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=D/'i52-neural-gap-v1';RUN=R/'r32-i52-neural-gap-v1'
MODELS={'teacher':'5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619','fusion':'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'}
DOMAINS={'daily':3,'business':3,'narrative':2,'education':2,'context':2,'colloquial':2,'entities':1,'technical':1}
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return json.loads(b)
def lines(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return [json.loads(s) for s in b.splitlines()]
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def grams(s):
 s=''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
 return {s[i:i+3] for i in range(len(s)-2)} or {s}
def near(g,gs):return max((len(g&q)/len(g|q) for q in gs),default=0)
def select(tr,protected,seen,quota=DOMAINS):
 blocked=set(seen);gs=[]
 for r in protected:
  blocked.update(r[k] for k in ('id','article','group','source_id') if isinstance(r.get(k),str))
  if r.get('source'):gs.append(grams(r['source']))
 out=[]
 for d in ('zh-my','my-zh'):
  for domain,n in quota.items():
   pool=sorted((r for r in tr if r['direction']==d and r['domain']==domain),key=lambda r:sha(('I52-fixed-v1:'+r['source_sha256']).encode()))
   k=0
   for r in pool:
    if r['id'] in blocked or r['article'] in blocked or not 0<r['response_start']<=350:continue
    g=grams(r['source']);j=near(g,gs)
    if j>=.8:continue
    assert sha(r['source'].encode())==r['source_sha256'] and sha(r['target'].encode())==r['target_sha256']
    out.append(dict(id=r['id'],article=r['article'],direction=d,domain=domain,source=r['source'],reference=r['target'],source_sha256=r['source_sha256'],target_sha256=r['target_sha256'],prompt_ids=r['input_ids'][:r['response_start']],reference_origin=r['teacher'],max_protected_trigram=j))
    blocked.update((r['id'],r['article']));gs.append(g);k+=1
    if k==n:break
   assert k==n,(d,domain,k,n)
 return out
def check_raw(root,r,prompt,model,files):
 assert r['model_sha256']==MODELS[model]
 f=root/r['request_directory']
 for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
  p=f/n;assert sha(p.read_bytes())==r[k],p;files[str(p.relative_to(R))]=r[k]
 a=read(f/'request.json');b=read(f/'response.json')
 assert a['prompt']==prompt and a['temperature']==0 and a['top_k']==1
 assert b['tokens']==r['raw_tokens'] and b['content'].strip()==r['text'].strip()
 return a
def prepare():
 tr=lines(F/'train-lineage.jsonl','81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018');by={r['id']:r for r in tr};assert len(by)==2000
 dev=lines(F/'dev-lineage.jsonl','d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0')
 nat=read(R/'r31-k64-small-v1/flores-zhmy200.json','2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')['rows']
 protected=dev+nat;seen=set();pins={}
 for p in sorted(R.glob('r32-*/**/runs.jsonl')):
  b=p.read_bytes();pins[str(p.relative_to(R))]=sha(b);seen.update(r['id'].split(':')[0] for r in map(json.loads,b.splitlines()))
 for p in sorted(D.glob('**/*.json')):
  if p.name not in ('panel.json','plan.json','calibration.json','development.json','contract.json'):continue
  x=read(p)
  if isinstance(x,dict) and isinstance(x.get('rows'),list):
   protected.extend(r for r in x['rows'] if isinstance(r,dict));pins[str(p.relative_to(R))]=sha(p.read_bytes())
 p=D/'i01-source-target-v1/train.jsonl';protected+=lines(p,'255a56d11b1bee44b7fc015d682db530cd6e292f14f11a801cf706194b737472');pins[str(p.relative_to(R))]=sha(p.read_bytes())
 protected.extend(by[i] for i in seen if i in by)
 rows=select(tr,protected,seen)
 assert len(rows)==32 and len({r['article'] for r in rows})==32
 O.mkdir(mode=0o700);dump(O/'panel.json',dict(rows=rows,status='I52_SOURCE_ONLY_SCREEN_NOT_INDEPENDENT'))
 dump(O/'selection.json',dict(panel_sha256=sha((O/'panel.json').read_bytes()),prior_pins=pins,quotas=DOMAINS,limits='Historical R31 TRAIN only; sample selected before reading teacher text or fresh Fusion outputs. Scoped exclusion from prior observed R32 IDs and panels, not unseen by model or independent test. Domain quotas not population weights.'))
 print('PANEL',sha((O/'panel.json').read_bytes()),len(rows))
def analyze():
 p=read(O/'panel.json');s=read(O/'selection.json');assert s['panel_sha256']==sha((O/'panel.json').read_bytes())
 c=read(RUN/'complete.json');result=read(RUN/'result.json',c['result_sha256']);assert c['requests']==34 and result['rows']==32
 by={r['id']:r for r in p['rows']};files={};teachers={};students={};pins={}
 for j in sorted(R.glob('r31-wave01-k128-b*/K128_Q4/runs.jsonl')):
  b=j.read_bytes();pins[str(j.relative_to(R))]=sha(b)
  for r in map(json.loads,b.splitlines()):
   if r['repeat'] or r['id'] not in by:continue
   assert r['id'] not in teachers
   req=check_raw(j.parent,r,by[r['id']]['prompt_ids'],'teacher',files);teachers[r['id']]=(r,req)
 j=RUN/'fusion/runs.jsonl';assert sha(j.read_bytes())==result['metrics']['fusion']['journal_sha256']
 for r in lines(j):
  req=check_raw(j.parent,r,by[r['id']]['prompt_ids'],'fusion',files)
  if r['repeat']:
   assert students[r['id']]['raw_tokens']==r['raw_tokens'] and students[r['id']]['text']==r['text'];continue
  assert r['id'] not in students
  assert req==teachers[r['id']][1],(r['id'],'teacher/student request mismatch')
  students[r['id']]=r
 assert set(by)==set(teachers)==set(students) and len(files)==198
 for r in p['rows']:
  t=teachers[r['id']][0];f=students[r['id']]
  r.update(teacher=t['text'],fusion=f['text'],teacher_finish=t['finish'],fusion_finish=f['finish'],teacher_response_sha256=t['response_sha256'],fusion_response_sha256=f['response_sha256'])
 dump(O/'result.json',dict(rows=p['rows'],files=files,teacher_journal_pins=pins,eval_result_sha256=c['result_sha256'],status='ACTUAL_MATCHED_PAIR_PENDING_SOURCE_ADJUDICATION',limits='Same serialized generation request, teacher historical Q4 vs student MP/Fusion; not isolated pruning causality. Reference historical screened not gold. No automatic training admission.'))
 print('RESULT',sha((O/'result.json').read_bytes()),len(files),len(students))
if __name__=='__main__':{'prepare':prepare,'analyze':analyze}[sys.argv[1]]()
