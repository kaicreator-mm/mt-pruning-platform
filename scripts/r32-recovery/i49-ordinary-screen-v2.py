"""I49: prospective ordinary sentence screen; no training or qualification."""
import collections,hashlib,json,pathlib,re,unicodedata as U
R=pathlib.Path.home()/'.cache/mt-pruning'; D=R/'r32-capability-recovery-v2'; F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p,h=None):
 b=p.read_bytes()
 if h: assert sha(b)==h,p
 return json.loads(b)
def lines(p,h=None):
 b=p.read_bytes()
 if h: assert sha(b)==h,p
 return [json.loads(s) for s in b.splitlines()]
def grams(s):
 s=''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
 return {s[i:i+3] for i in range(len(s)-2)} or {s}
def near(g,gs):return max((len(g&q)/len(g|q) for q in gs),default=0)
def select(tr,protected,seen,teachers):
 blocked=set(seen); gs=[]
 for r in protected:
  blocked.update(r[k] for k in ('id','article','group','source_id') if isinstance(r.get(k),str))
  if isinstance(r.get('source'),str):gs.append(grams(r['source']))
 out=[]
 for direction in ('zh-my','my-zh'):
  neg=r'不|没|禁止|不得|未' if direction=='zh-my' else r'မ[^\s]{1,35}(?:ဘူး|ပါနှင့်|ရပါ|နိုင်|ရှိ|သေး)'
  def kind(r):
   s=r['source']
   return 'number' if any(c.isdecimal() for c in s) else 'negation_candidate' if re.search(neg,s) else 'ordinary'
  pool=sorted((r for r in tr if r['direction']==direction),key=lambda r:sha(('I49-v1:'+r['source_sha256']).encode()))
  for k in ('number','negation_candidate','ordinary'):
   n=0; domains=collections.Counter()
   for r in pool:
    if kind(r)!=k or r['id'] in blocked or r['article'] in blocked or r['id'] not in teachers or domains[r['domain']]>=2:continue
    if not 0<r['response_start']<=350 or r['input_ids'][-1]!=120025:continue
    g=grams(r['source']);v=near(g,gs)
    if v>=.8:continue
    assert sha(r['source'].encode())==r['source_sha256'] and sha(r['target'].encode())==r['target_sha256']
    t=teachers[r['id']]
    if t['finish']!='eos' or not t['text'].strip():continue
    out.append(dict(id=r['id'],article=r['article'],direction=direction,source=r['source'],source_sha256=r['source_sha256'],reference=r['target'],target_sha256=r['target_sha256'],prompt_ids=r['input_ids'][:r['response_start']],domain=r['domain'],stratum=k,teacher_text=t['text'],teacher_model_sha256=t['model_sha256'],max_prior_trigram_jaccard=v,split='historical_train_source_screen'))
    blocked.update((r['id'],r['article']));gs.append(g);domains[r['domain']]+=1;n+=1
    if n==2:break
   assert n==2,(direction,k,n)
 return out
def main():
 tr=lines(F/'train-lineage.jsonl','81f4a7503bad0b80395b5ee9c108a11c95d5232bf6cebd5ad998de641d608018')
 protected=lines(F/'dev-lineage.jsonl','d06c120da16c862c18c0a702c9e29cc390f5aee918f109af01d2fd323f5731f0')+read(R/'r31-k64-small-v1/flores-zhmy200.json','2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')['rows']
 seen=set();pins={};teachers={}
 for p in sorted(D.glob('**/*.json')):
  if p.name not in ('plan.json','panel.json','train.json','calibration.json','development.json','contract.json'):continue
  x=read(p)
  if not isinstance(x,dict):continue
  rows=x.get('rows',[])
  if isinstance(rows,list):protected.extend(r for r in rows if isinstance(r,dict));pins[str(p.relative_to(R))]=sha(p.read_bytes())
 for p in sorted(R.glob('r32-*/**/runs.jsonl')):
  for r in lines(p):seen.add(r['id'].split(':')[0])
  pins[str(p.relative_to(R))]=sha(p.read_bytes())
 p=D/'i01-source-target-v1/train.jsonl';protected+=lines(p,'255a56d11b1bee44b7fc015d682db530cd6e292f14f11a801cf706194b737472');pins[str(p.relative_to(R))]=sha(p.read_bytes())
 for p in sorted(R.glob('r31-wave01-k128-b*/K128_Q4/runs.jsonl')):
  for r in lines(p):
   if not r['repeat']:
    assert r['id'] not in teachers and r['model_sha256']=='5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619'
    teachers[r['id']]=r
  pins[str(p.relative_to(R))]=sha(p.read_bytes())
 assert len(tr)==2000 and len(teachers)==4000
 by={r['id']:r for r in tr}
 protected.extend(by[i] for i in seen if i in by)
 rows=select(tr,protected,seen,teachers)
 assert len(rows)==12 and len({r['article'] for r in rows})==12
 o=D/'i49-ordinary-screen-v2';o.mkdir(mode=0o700)
 p=o/'panel.json'
 with p.open('x') as f:json.dump(dict(rows=rows,pins=pins,status='SOURCE_SCREEN_NOT_INDEPENDENT_TEST',limits='Selection uses source only, teacher EOS availability and scoped prior R32 IDs/panels; teacher text historical, not gold. Negation regex is candidate heuristic. No training or qualification.'),f,ensure_ascii=False,sort_keys=True)
 print('I49_PANEL',sha(p.read_bytes()),len(rows),collections.Counter((r['direction'],r['stratum']) for r in rows),max(r['max_prior_trigram_jaccard'] for r in rows))
if __name__=='__main__':main()
