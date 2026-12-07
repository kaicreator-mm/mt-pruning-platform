"""L11 deterministic source-role plan; no model execution or training."""
import collections as C, hashlib,json,pathlib as P,unicodedata as U,difflib
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen';O=R/'r33-evidence-v1/l11-train-plan-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(s):return ''.join(U.normalize('NFC',s).casefold().split())
def hs(s):return hashlib.sha256(s.encode()).hexdigest()
def main():
 m=F/'dataset-manifest.json';assert sha(m)=='b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d'
 manifest=json.loads(m.read_text());data={}
 for role in ('train','dev'):
  p=F/(role+'-lineage.jsonl');assert sha(p)==manifest['files'][p.name]['sha256'];data[role]=[json.loads(x) for x in p.open()]
 assert len(data['train'])==2000 and len(data['dev'])==400
 known_held={canon(x['source']) for x in data['dev']};held_ids={x['id'] for x in data['dev']};used=set();pins={}
 native=R/'r31-k64-small-v1/flores-zhmy200.json';assert sha(native)=='2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63'
 known_held.update(canon(x['source']) for x in json.loads(native.read_text())['rows'])
 for root in (D,R/'r33-evidence-v1'):
  for p in sorted(root.glob('*/plan.json'))+sorted(root.glob('*/training-plan.json')):
   q=json.loads(p.read_text());rows=q.get('rows',[]);pins[str(p.relative_to(R))]=sha(p)
   if not isinstance(rows,list):continue
   for x in rows:
    if not isinstance(x,dict):continue
    if 'id' in x:used.add(x['id'])
    if x.get('split') in ('dev','holdout','outcome','protect','test') or 'block-loop-dev01' in str(x.get('id','')) or x.get('role') in ('dev','holdout','protect','test'):
     if 'id' in x:held_ids.add(x['id'])
     if isinstance(x.get('source'),str):known_held.add(canon(x['source']))
 assert not {x['article'] for x in data['train']}&{x['article'] for x in data['dev']}
 def near(a,b):
  if min(len(a),len(b))<.82*max(len(a),len(b)):return False
  return difflib.SequenceMatcher(None,a,b,autojunk=False).ratio()>=.9
 selected=[];reject=C.Counter();selected_canon=set()
 for d in ('zh-my','my-zh'):
  pool=[]
  for x in data['train']:
   if x['direction']!=d:continue
   a=canon(x['source']);ids=x['input_ids'];st=x['response_start']
   assert hs(x['source'])==x['source_sha256'] and hs(x['target'])==x['target_sha256']
   if x['id'] in held_ids or a in known_held:reject['held_exact']+=1;continue
   if len(ids)>160 or len(ids)-st<4 or not 0<st<len(ids) or ids[-1]!=120025:reject['length']+=1;continue
   if x['review_evidence']['kind'] not in ('STRONG_MULTI_TEACHER_LOW_RISK','STRONG_MULTI_TEACHER_LOGIC_GUARDED','PRIOR_STRICT_SEMANTIC_SCREEN_CORROBORATED'):reject['review']+=1;continue
   pool.append(x)
  pool.sort(key=lambda x:hs('la2-l11-127:'+x['id']))
  def pick(role,domain=None,teacher=None):
   for x in pool:
    a=canon(x['source'])
    if domain and x['domain']!=domain:continue
    if teacher and x['teacher']!=teacher:continue
    if x['id'] in used or a in selected_canon:continue
    if any(near(a,b) for b in known_held|selected_canon):reject['near']+=1;continue
    selected.append(dict(x,la2_role=role));selected_canon.add(a);used.add(x['id']);return True
   return False
  # Prefer one historically reviewed K128 target each direction if not already used;
  # never force target imbalance or use a held source to fill the quota.
  k=pick('fit',teacher='k128')
  for domain in ('daily','business','education','colloquial','narrative','technical','entities')[:7 if k else 8]:
   assert pick('fit',domain=domain) or pick('fit'),(d,domain)
  while sum(x['direction']==d and x['la2_role']=='fit' for x in selected)<8:assert pick('fit')
  for domain in ('daily','business','technical','colloquial'):
   assert pick('selection',domain=domain) or pick('selection')
 assert C.Counter((x['direction'],x['la2_role']) for x in selected)=={(d,r):n for d in ('zh-my','my-zh') for r,n in [('fit',8),('selection',4)]}
 assert len({x['article'] for x in selected})==24 and len(selected_canon)==24
 assert not selected_canon&known_held
 O.mkdir(mode=0o700)
 plan=dict(status='FROZEN_L11_HISTORICAL_TRAIN_ROLE_PLAN',rows=selected,seed=127,model_sha256='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170',window=[15,19],max_sequence=160,rank=4,params=18433,lr=.001,steps=8,loss='response CE + .25 same-prefix frozen Fusion top32+tail KL',gate='bounded .5*sigmoid, initial .25; bridge output norm <= .1 input norm',selection_gate='per-direction source mean CE at least 1% lower than base, no source CE worsening >5%, loop at least 1% lower vs matched single both directions; no native admission by proxy',history_pins=pins,held_count=len(known_held),reject=dict(reject),dataset_sha256=sha(m),limits='Both fit and selection from historical admitted TRAIN pool, disjoint articles and exact/near source checks vs available held and selected; not independent fresh validation; no #13 access. K128 targets if eligible are prior selected text, not live K128 logits or hidden distillation. Selection not trained on. New independent-of-fit builder panel separately frozen before L12.')
 p=O/'plan.json'
 with p.open('x') as f:json.dump(plan,f,ensure_ascii=False,sort_keys=True,indent=2)
 print('PLAN',sha(p),C.Counter((x['direction'],x['la2_role'],x['teacher']) for x in selected),'held',len(known_held),'history plans',len(pins),'reject',dict(reject),flush=True)
if __name__=='__main__':main()
