"""I58 source-first mask-specific training cohort; historical reviewed targets, no automatic admission."""
import pathlib as P,json,hashlib,unicodedata as U,collections,sys
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=D/'i58-primary-cohort-v1'
DIRS=('zh-my','my-zh');STRATA=('quantity_identifier','term_entity_domain','logic','ordinary')
def sha(b):return hashlib.sha256(b).hexdigest()
def rd(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return json.loads(b)
def lines(p,h=None):
 b=p.read_bytes()
 if h:assert sha(b)==h,p
 return list(map(json.loads,b.splitlines()))
def grams(s):
 s=''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
 return {s[i:i+3] for i in range(len(s)-2)} or {s}
def near(g,gs):return max((len(g&q)/len(g|q) for q in gs),default=0)
def eligible_target(r):
 e=r['review_evidence'];a=e.get('prior',{}).get('assessment',{})
 return e['kind']=='PRIOR_STRICT_SEMANTIC_SCREEN_CORROBORATED' and a.get('a')==4 and a.get('f')==2 and a.get('uncertain') is False and a.get('e')==[] and a.get('evidence_status')=='not_required'
def stratum(r):
 risk=r['review_evidence'].get('risk',[])
 # Risk categories are retrieval metadata, not proven error labels.
 return next((k for k in STRATA[:-1] if k in risk),'ordinary' if not risk else 'other')
def validate(rows):
 assert len(rows)==136 and len({r['id'] for r in rows})==len({r['article'] for r in rows})==136
 expected={(d,k,role):n for d in DIRS for k in STRATA for role,n in ([('fit',12),('held',4)] if k!='ordinary' else [('replay',12),('retention',8)])}
 assert collections.Counter((r['direction'],r['stratum'],r['role']) for r in rows)==expected
def main():
 tr=lines(F/'train-lineage.jsonl','81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018');by={r['id']:r for r in tr};assert len(by)==2000
 dev=lines(F/'dev-lineage.jsonl','d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0')
 nat=rd(R/'r31-k64-small-v1/flores-zhmy200.json','2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')['rows']
 old=rd(D/'i52-neural-gap-v1/selection.json','deecc46d5682bd5ec2b95419787fa9c85868b9bf91fa107e8a6bed95166f39dc')
 prot=dev+nat;seen=set();pins={}
 def walk(v):
  if isinstance(v,dict):
   for k,x in v.items():
    if k in ('id','source_id','article','group') and isinstance(x,str):
     seen.add(x.split(':')[0])
    if k=='source' and isinstance(x,str):prot.append({'source':x})
    else:walk(x)
  elif isinstance(v,list):
   for x in v:walk(x)
  elif isinstance(v,str) and v.startswith('gemini-scale01-'):seen.add(v.split(':')[0])
 for n,h in old['prior_pins'].items():
  p=R/n;b=p.read_bytes();assert sha(b)==h,p;pins[n]=h
  if p.suffix=='.jsonl':
   for x in map(json.loads,b.splitlines()):
    if p.name=='runs.jsonl':seen.add(x['id'].split(':')[0])
    else:walk(x)
  else:walk(json.loads(b))
 for p in sorted(R.glob('r32-*/**/runs.jsonl')):
  b=p.read_bytes();pins[str(p.relative_to(R))]=sha(b);seen.update(x['id'].split(':')[0] for x in map(json.loads,b.splitlines()))
 # Include later actual frozen role assignments and proposed panels, not just free generation.
 for sub in ('i53-concept-groups-v1/result.json','i53-composition-baseline-v1/roles.json','i54-functional-composition-v1/train.json','i56-primary-transfer-v1/paired-result.json','i57-primary-retention-v1/result.json'):
  p=D/sub;b=p.read_bytes();pins[str(p.relative_to(R))]=sha(b);walk(json.loads(b))
 prot.extend(by[i] for i in seen if i in by)
 blocked=seen|{r[k] for r in prot for k in ('id','article','group','source_id') if isinstance(r.get(k),str)}
 gs=[grams(r['source']) for r in prot if r.get('source')]
 counts=collections.Counter();pool=[]
 for r in tr:
  d,k=r['direction'],stratum(r)
  if not eligible_target(r):continue
  counts[d,k,'strict']+=1
  if k not in STRATA or r['id'] in blocked or r['article'] in blocked or not 0<r['response_start']<len(r['input_ids'])<=384:continue
  g=grams(r['source']);j=near(g,gs)
  if j>=.8:continue
  assert sha(r['source'].encode())==r['source_sha256'] and sha(r['target'].encode())==r['target_sha256'] and r['input_ids'][-1]==120025
  pool.append(dict(r,stratum=k,max_prior_trigram=j));counts[d,k,'eligible']+=1
 # Freeze all roles by risk/domain and deterministic hash before any candidate output.
 # Round robin domains within each stratum, retain roles even if target review rejects a row.
 rows=[];chosen=set();cg=[]
 for d in DIRS:
  for k in STRATA:
   c=[r for r in pool if r['direction']==d and r['stratum']==k];domains=sorted({r['domain'] for r in c})
   buckets={v:sorted((r for r in c if r['domain']==v),key=lambda r:sha(('I58-fixed:'+r['source_sha256']).encode())) for v in domains}
   n=20 if k=='ordinary' else 16;kept=[]
   while len(kept)<n:
    progress=False
    for v in domains:
     while buckets[v]:
      r=buckets[v].pop(0);g=grams(r['source'])
      if r['article'] in chosen or near(g,cg)>=.8:continue
      chosen.add(r['article']);cg.append(g);kept.append(r);progress=True;break
     if len(kept)==n:break
    if not progress:break
   assert len(kept)==n,(d,k,len(kept),n,dict(counts))
   # Spread prospective held/retention across the same domain rotation.
   heldidx={0,4,8,12} if k!='ordinary' else {0,2,5,7,10,12,15,17}
   for i,r in enumerate(kept):
    role=('retention' if i in heldidx else 'replay') if k=='ordinary' else ('held' if i in heldidx else 'fit')
    rows.append(dict(id=r['id'],article=r['article'],direction=d,stratum=k,domain=r['domain'],role=role,source=r['source'],target=r['target'],source_sha256=r['source_sha256'],target_sha256=r['target_sha256'],input_ids=r['input_ids'],response_start=r['response_start'],review_evidence=r['review_evidence'],teacher=r['teacher'],max_prior_trigram=r['max_prior_trigram']))
 validate(rows)
 report={d:{k:{t:counts[d,k,t] for t in ('strict','eligible')} for k in STRATA} for d in DIRS}
 rolecounts={role:dict(collections.Counter(r['domain'] for r in rows if r['role']==role)) for role in ('fit','replay','held','retention')}
 O.mkdir(mode=0o700)
 result=dict(status='FROZEN_I58_COHORT_PENDING_SOURCE_REVIEW_AND_BASELINE',rows=rows,counts=report,domain_counts=rolecounts,prior_pins=pins,limits='Historical R31 TRAIN exposed to prior scale training; disjoint from observed R32 diagnostic/free-generation and frozen role identities and protected dev/native, not independent. Prior LLM 4/2/no uncertainty, not gold. Risk metadata not verified error categories. Freeze roles before fresh baseline. Fit/replay require target admission and realistic coverage; held/retention require source-grounded baseline adjudication, no auto optimizer.')
 p=O/'cohort.json'
 with p.open('x') as f:json.dump(result,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
 with (O/'panel.json').open('x') as f:json.dump(dict(status='I58_FIXED_PROSPECTIVE_BASELINE_NOT_INDEPENDENT',rows=[dict(id=r['id'],direction=r['direction'],source=r['source'],reference=r['target'],prompt_ids=r['input_ids'][:r['response_start']]) for r in rows if r['role'] in ('held','retention')]),f,ensure_ascii=False,sort_keys=True)
 print('COHORT',sha(p.read_bytes()),sha((O/'panel.json').read_bytes()),len(pins),json.dumps(report),json.dumps(rolecounts),flush=True)
if __name__=='__main__':main()
