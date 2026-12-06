"""I54 fixed functional composition pilot, actual prior raw evidence; no role mutation."""
import pathlib as P,json,hashlib,unicodedata as U,collections,sys
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=D/'i54-functional-composition-v1'
MODEL='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
TEACHER='5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619'
# Each row: fact precision treatment, ordinary nonprecision actual failure control.
PAIRS=[('zh-my-001437','zh-my-001336','24 hours vs 248','copper vs iron; agreement term'),
 ('zh-my-000615','zh-my-001213','weekend vs Saturday and Monday','cat/yarn/sofa substitution'),
 ('my-zh-001441','my-zh-000934','Thursday 10 vs Wednesday 9','vegetables vs generic ingredients'),
 ('my-zh-001092','my-zh-001779','nearly threefold vs fourfold cost','approval vs modification; print completion vs delivery')]
REPLAY=['zh-my-000760','zh-my-001238','zh-my-001439','zh-my-000004','my-zh-001419','my-zh-001205','my-zh-001730','my-zh-001028']
HELD={'zh-my-000143':'Friday and next week','zh-my-000295':'3pm and 2:30pm, two hours','zh-my-000163':'Tuesday to Sunday, 8:30 to 17:30','zh-my-000843':'eighth century',
 'my-zh-000139':'48500 kyat inclusive of 3000 delivery','my-zh-000653':'2400 USD deposit','my-zh-000970':'8 minutes 20 seconds','my-zh-001781':'8am hall, 7:30 security'}
RETENTION=['zh-my-000657','zh-my-001041','zh-my-000495','zh-my-001933','zh-my-000091','zh-my-000313','my-zh-001040','my-zh-001130','my-zh-000635','my-zh-001929','my-zh-001879','my-zh-001633']
PINNED={'i52-neural-gap-v1/result.json':'1c35728430a85d15d99ede14a6f7ed78df1fb72c39452e42185e37e129279de2','i53-composition-baseline-v1/result.json':'1265afb9eb48dbde373ffa1635ecf349e63b1b116d521e79ee5b79c3cb6ff82f','i50-literal-protection-v1/result.json':'c32118d6d762c736cbb2ebdaa636cedf7dd6c20a088effe2d0ccc156c41cd5f8','i49-ordinary-screen-v2/panel.json':'ff394aa4640a65b79a090f26f894ee2da6a494549668d007d0db60307217f0e0'}
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return json.loads(b)
def lines(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return [json.loads(x) for x in b.splitlines()]
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def grams(s):
 s=''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
 return {s[i:i+3] for i in range(len(s)-2)} or {s}
def jac(a,b):return len(a&b)/len(a|b)
def full(i):return 'gemini-scale01-'+i
def validate_roles(role_ids):
 allids=[i for x in role_ids.values() for i in x];assert len(allids)==len(set(allids))==36
 assert all(len([i for i in v if i.startswith('zh-my-')])==len(v)//2 for v in role_ids.values())
def validate_pairs(by):
 for a,b,_,_ in PAIRS:
  x,y=by[full(a)],by[full(b)]
  assert x['direction']==y['direction'] and x['domain']==y['domain']
def raw(root,r,prompt,model,files):
 assert r['model_sha256']==model and r['finish']=='eos'
 f=root/r['request_directory']
 for n,k in [('request.json','request_sha256'),('response.json','response_sha256'),('server.log','server_log_sha256')]:
  p=f/n;assert sha(p.read_bytes())==r[k],p;files[str(p.relative_to(R))]=r[k]
 a=read(f/'request.json');b=read(f/'response.json');assert a['prompt']==prompt and a['temperature']==0 and a['top_k']==1
 assert b['tokens']==r['raw_tokens'] and b['content'].strip()==r['text'].strip()
 return a
def main():
 tr=lines(F/'train-lineage.jsonl','81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018');by={r['id']:r for r in tr};assert len(by)==2000
 dev=lines(F/'dev-lineage.jsonl','d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0')
 nat=read(R/'r31-k64-small-v1/flores-zhmy200.json','2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')['rows']
 prior={k:read(D/k,v) for k,v in PINNED.items()}
 role_ids={'precision_fit':[x[0] for x in PAIRS],'ordinary_fit':[x[1] for x in PAIRS],'replay':REPLAY,'held':list(HELD),'retention':RETENTION}
 validate_roles(role_ids);validate_pairs(by)
 ids={full(i) for v in role_ids.values() for i in v}
 # Keep the old I53 held/retention roles protected: can be eval-only but never fit or replay.
 old=prior['i53-composition-baseline-v1/result.json']['rows'];blocked={r['id'] for r in old if r['role'] in ('held','retention')}
 fit={full(i) for k in ('precision_fit','ordinary_fit','replay') for i in role_ids[k]}
 assert not fit&blocked
 protected=dev+nat;pg=[grams(r['source']) for r in protected];pi={r[k] for r in protected for k in ('id','article','group','source_id') if isinstance(r.get(k),str)}
 files={};t={};s={};requests={};origins={}
 for j in sorted(R.glob('r31-wave01-k128-b*/K128_Q4/runs.jsonl')):
  for r in lines(j):
   if r['repeat'] or r['id'] not in ids:continue
   assert r['id'] not in t
   q=by[r['id']];requests[r['id']]=raw(j.parent,r,q['input_ids'][:q['response_start']],TEACHER,files);t[r['id']]=r
 for name in ('i53-composition-baseline-v1','i52-neural-gap-v1','i49-ordinary-screen-v2','i50-literal-protection-v1'):
  j=R/('r32-'+name)/'fusion/runs.jsonl'
  for r in lines(j):
   if r['repeat']:continue
   i=r['id']
   if name.startswith('i50'):
    if not i.endswith(':raw'):continue
    i=i.removesuffix(':raw')
   if i not in ids or i in s:continue
   q=by[i];assert raw(j.parent,r,q['input_ids'][:q['response_start']],MODEL,files)==requests[i]
   s[i]=r;origins[i]=name
 assert set(t)==set(s)==ids and len(files)==216
 rows=[];gs=[];articles=set()
 for role,rr in role_ids.items():
  for id in rr:
   i=full(id);r=by[i];assert r['article'] not in articles and i not in pi and r['article'] not in pi
   g=grams(r['source']);assert max((jac(g,x) for x in pg+gs),default=0)<.8
   gs.append(g);articles.add(r['article'])
   assert sha(r['source'].encode())==r['source_sha256'] and sha(r['target'].encode())==r['target_sha256']
   assert 0<r['response_start']<len(r['input_ids'])<=512 and r['input_ids'][-1]==120025
   rows.append(dict(id=i,role=role,direction=r['direction'],domain=r['domain'],article=r['article'],source=r['source'],target=r['target'],input_ids=r['input_ids'],response_start=r['response_start'],source_sha256=r['source_sha256'],target_sha256=r['target_sha256'],review_kind=r['review_evidence']['kind'],teacher=t[i]['text'],fusion=s[i]['text'],baseline_origin=origins[i],fact=HELD.get(id)))
 byrow={r['id']:r for r in rows};schedule=[]
 # 8 optimizer steps: two direction-specific fit examples plus two common replay.
 # Same row weights, replay identities, order and 4 passes over each fit row.
 for k in range(8):
  p=k%2;q=k%4
  schedule.append(dict(step=k+1,precision_fit=[full(PAIRS[p][0]),full(PAIRS[2+p][0])],ordinary_fit=[full(PAIRS[p][1]),full(PAIRS[2+p][1])],replay=[full(REPLAY[q]),full(REPLAY[4+q])]))
 budget={}
 for arm in ('precision_fit','ordinary_fit'):
  budget[arm]={d:{'prompt':sum(byrow[i]['response_start'] for a in schedule for i in a[arm]+a['replay'] if byrow[i]['direction']==d),'target':sum(len(byrow[i]['input_ids'])-byrow[i]['response_start'] for a in schedule for i in a[arm]+a['replay'] if byrow[i]['direction']==d)} for d in ('zh-my','my-zh')}
 for d in ('zh-my','my-zh'):
  for k in ('prompt','target'):
   a,b=[budget[x][d][k] for x in budget];assert abs(a-b)/max(a,b)<=.15,(d,k,a,b)
 O.mkdir(mode=0o700)
 plan=dict(status='I54_SCOPED_MATCHED_COMPOSITION_PLAN',rows=rows,pairs=PAIRS,schedule=schedule,seed=127,steps=8,lr=5e-5,weights=[.25]*4,budget=budget,files=files,prior_pins=PINNED,limits='Small builder-scoped pilot, historical R31 TRAIN previously exposed, no independent hold. Same loss and optimizer; target/prompt token counts not identical; direction/domain matched and within 15% with common replay. Precision vs other errors is one data-composition contrast, not isolated error-feature causality. I53 prior roles preserved. Only held/retention used for admission; both arms must beat Fusion and treatment must outperform ordinary on held facts, no regression of retained facts, then native200 conditional.')
 dump(O/'train.json',plan)
 dump(O/'panel.json',dict(rows=[dict(id=r['id'],direction=r['direction'],source=r['source'],reference=r['target'],prompt_ids=r['input_ids'][:r['response_start']]) for r in rows if r['role'] in ('held','retention')],status='I54_PROSPECTIVE_HELD_RETENTION_NOT_INDEPENDENT'))
 print('PLAN',sha((O/'train.json').read_bytes()),sha((O/'panel.json').read_bytes()),json.dumps(budget),len(files))
if __name__=='__main__':main()
