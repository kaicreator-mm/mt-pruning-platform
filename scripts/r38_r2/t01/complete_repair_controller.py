"""Fail-closed controller for the bound matrix. No model launch entrypoint until all gates are bound."""
import json,hashlib,pathlib as P,os,sys,collections
from compare_route_audit import compare,parse,SELECT
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 tmp=p.with_suffix('.tmp')
 with tmp.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def ordered(plan):
 cs=plan['configs'];by={c['id']:c for c in cs};assert len(cs)==len(by)==29
 arms=('original','loop_off','engram_off','loop_zero','engram_zero','engram_reject','loop_trained','engram_trained')
 # Complete paired gates as early as possible; never launch unrelated arms after failure.
 result=[]
 for a in arms:
  result += [by[k+'__'+a] for k in ('direct_repaired','route_old','route_repaired')]
  if 'bridge_repaired__'+a in by:result.append(by['bridge_repaired__'+a])
 assert len(result)==29 and set(by)=={x['id'] for x in result}
 return result
def preflight(plan,gate_contract,activation=None):
 assert plan['status']=='EXACT_ASSETS_BOUND_PROPOSED_NOT_EXECUTION_AUTHORITY'
 assert plan['consumed']==9 and plan['proposed_cap']==38 and plan['no_model_launch']
 required={'direct_full_vocab','same_arm_observer_parity','route_scope','local_bridge','logical_kv_causal','off_visit_lookup','resource','exact_activation'}
 assert set(gate_contract['gates'])==required
 blockers=[k for k,v in gate_contract['gates'].items() if v['state']!='BOUND']
 # A prospective contract is not authority. This controller version intentionally has
 # no launch action; a later exact reviewed integration must supply it.
 if activation is None or activation.get('status')!='ACTIVE_EXACT_REVIEWED_DELTA':blockers.append('NO_ACTIVE_DELTA')
 blockers.append('NO_MODEL_LAUNCH_ENTRYPOINT_IN_THIS_REVISION')
 return {'status':'HOLD_PRELAUNCH','blockers':blockers,'model_launches':0,'consumed':9,'proposed_cap':38,'order':[c['id'] for c in ordered(plan)]}
def ledger_state(plan,entries):
 seq=ordered(plan);launches=[];done=set();failed=False
 for e in entries:
  assert not failed,'event after HOLD'
  i=len(launches)
  if e['event']=='LAUNCH':
   assert i<29 and (not launches or launches[-1] in done)
   assert e['config']==seq[i]['id'] and e['cumulative_consumed']==9+i+1
   launches.append(e['config'])
  elif e['event']=='RESULT':
   assert launches and e['config']==launches[-1] and e['config'] not in done
   assert e['verdict'] in ('PASS_CONFIG','HOLD')
   done.add(e['config']);failed=e['verdict']=='HOLD'
  else:raise ValueError('unknown ledger event')
 return {'consumed':9+len(launches),'launched':launches,'completed':len(done),'hold':failed or bool(launches and launches[-1] not in done),'next':seq[len(launches)]['id'] if len(launches)<29 and not failed and (not launches or launches[-1] in done) else None}
def route_gate(old,new,arm):
 a,b=parse(old),parse(new)
 eligible=arm not in ('original','loop_off','engram_off')
 x=compare(a,b,eligible)
 if arm in ('loop_zero','engram_zero'):
  required=set(SELECT)
  if not required<=set(x['changed_target_batches']):
   x['status']='HOLD_REQUIRED_TARGET_NOT_RESTORED'
 return x
def output_identity(actual,expected):
 return {'matches':sum(expected.get(k)==v for k,v in actual.items()),'required':len(expected),'pass':actual==expected}
if __name__=='__main__':
 p,g,o=map(P.Path,sys.argv[1:4]);assert not o.exists()
 write(o,preflight(json.loads(p.read_text()),json.loads(g.read_text())))
