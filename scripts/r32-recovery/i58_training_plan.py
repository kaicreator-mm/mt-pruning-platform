"""I58/59 build exact bounded, reviewed direct-Primary adaptation schedule."""
import pathlib as P,json,hashlib,collections,sys
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';O=D/'i58-primary-cohort-v1'
DIRS=('zh-my','my-zh');KINDS=('quantity_identifier','term_entity_domain','logic','ordinary')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,p
 return json.loads(p.read_text())
def make_schedule(rows,verdicts):
 groups={}
 for d in DIRS:
  for k in KINDS:
   pool=[r for r in rows if r['direction']==d and r['stratum']==k and r['role']==('replay' if k=='ordinary' else 'fit') and verdicts[r['id']]=='P']
   groups[d,k]=sorted(pool,key=lambda r:hashlib.sha256(('I58-admitted-v1:'+r['source_sha256']).encode()).hexdigest())[:9]
   assert len(groups[d,k])==9,(d,k,len(pool))
 out=[];steps=[]
 for j in range(9):
  # Each two updates: 1 row per functional group/direction and 1 replay per direction.
  # Rotate which function is paired with replay; each update has 2 rows per direction.
  k=[KINDS[(j+n)%3] for n in range(3)]
  a=[groups['zh-my',k[0]][j],groups['my-zh',k[2]][j],groups['zh-my',k[1]][j],groups['my-zh','ordinary'][j]]
  b=[groups['zh-my',k[2]][j],groups['my-zh',k[0]][j],groups['zh-my','ordinary'][j],groups['my-zh',k[1]][j]]
  for rs in (a,b):
   assert collections.Counter(r['direction'] for r in rs)=={'zh-my':2,'my-zh':2}
   assert collections.Counter(r['role'] for r in rs)=={'fit':3,'replay':1}
   steps.append(dict(step=len(steps)+1,ids=[r['id'] for r in rs],weights=[.25]*4));out+=rs
 assert len(steps)==18 and len(out)==len({r['id'] for r in out})==72
 return out,steps
def main():
 cohort=rd(O/'cohort.json','0228deacaa3e958aad9f7d9751a62f523053716278c550e395578cc08c1329fb')
 base=rd(O/'baseline-result.json','78cfaf53367ea09a5fb27a1e4b93a211df33b7c28fa923d53712e0ee3efc4f9e')
 bridge=rd(O/'bridge-preflight.json','c3105ba4f68b9bcd0fdde88f05a7cfa29b005f34ce8bb41cd5f0b76b9e8dc6ce')
 t=rd(O/'target-verdicts.json');v=rd(O/'baseline-verdicts.json')
 assert t['cohort_sha256']==sha(O/'cohort.json') and v['result_sha256']==sha(O/'baseline-result.json')
 by={r['id']:r for r in cohort['rows']};assert len(by)==136
 verdicts={r['id']:r['verdict'] for r in t['rows']};assert len(verdicts)==len(t['rows'])==96 and set(verdicts)=={i for i,r in by.items() if r['role'] in ('fit','replay')}
 assert collections.Counter(verdicts.values())=={'P':86,'H':7,'F':3}
 b={r['id']:r for r in v['rows']};assert len(b)==len(v['rows'])==40 and set(b)=={i for i,r in by.items() if r['role'] in ('held','retention')}
 assert all(r['role']==by[i]['role'] for i,r in b.items())
 counts={}
 for d in DIRS:
  held=[r for i,r in b.items() if by[i]['direction']==d and r['role']=='held' and r['target']=='P']
  ret=[r for i,r in b.items() if by[i]['direction']==d and r['role']=='retention' and r['target']=='P']
  counts[d]=dict(held_fail=sum(r['primary_fusion']=='F' for r in held),held_pass=sum(r['primary_fusion']=='P' for r in held),retention_pass=sum(r['primary_fusion']=='P' for r in ret))
  assert counts[d]['held_fail']>=4 and counts[d]['held_pass']>=6 and counts[d]['retention_pass']>=3
 assert bridge['status']=='PASS_PRIMARY_MASK_ROUTE_AND_TARGET_CPU_BRIDGE_PREFLIGHT' and len(bridge['targets'])==336
 rows,steps=make_schedule(cohort['rows'],verdicts)
 assert all(r['id'] not in b for r in rows)
 budget={d:{'prompt':sum(r['response_start'] for r in rows if r['direction']==d),'target':sum(len(r['input_ids'])-r['response_start'] for r in rows if r['direction']==d)} for d in DIRS}
 for r in rows:
  assert hashlib.sha256(r['source'].encode()).hexdigest()==r['source_sha256'] and hashlib.sha256(r['target'].encode()).hexdigest()==r['target_sha256']
  assert 0<r['response_start']<len(r['input_ids'])<=384 and r['input_ids'][-1]==120025
 p=O/'training-plan.json';result=dict(status='ADMITTED_SCOPED_PRIMARY_DIRECT_MASK_ADAPTATION_PILOT',model_sha256=bridge['model_sha256'],mask_sha256=bridge['mask_sha256'],bridge_sha256=sha(O/'bridge-preflight.json'),cohort_sha256=sha(O/'cohort.json'),baseline_sha256=sha(O/'baseline-result.json'),target_verdict_sha256=sha(O/'target-verdicts.json'),baseline_verdict_sha256=sha(O/'baseline-verdicts.json'),rows=rows,schedule=steps,seed=127,lr=5e-5,steps=18,counts=counts,budget=budget,limits='72 distinct reviewed historical TRAIN rows (54 fit+18 replay), 9 per direction/function group and replay, one pass, no held/retention consumption. Same full sequence per-example CE and optimizer family; different mask and larger diverse cohort vs I54, cannot isolate data vs mask training causal effect. Primary-Fusion zero-update actual anchor. Historical TRAIN exposed; risk tags not actual fit failure labels; no human gold. Known-correct baseline 19 named facts; held failures10; retention only 7 ordinary correct, and limited domains; scoped pilot only. No automatic native200/promotion.')
 with p.open('x') as f:json.dump(result,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
 print('PLAN',sha(p),json.dumps(counts),json.dumps(budget),flush=True)
if __name__=='__main__':main()
