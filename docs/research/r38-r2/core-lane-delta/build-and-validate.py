"""Prospective dependency delta only. Never mutates the active DAG."""
import json,hashlib,copy,collections
from pathlib import Path
root=Path('docs/research/r38-r2')
out=root/'core-lane-delta'
def read(p,h):
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h,(p,h)
 return json.loads(b)
def write(p,x):
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
dag=read(root/'task-dag.json','dedd690fe10c22d534fbd4fa57013e69b131a727b96e907796eb81ff22b47fdd')
pack=read(root/'activation/effective-task-packs.json','8b9ff58ff0708cafe4777af3df62c76b66a2b066e5b9fe5786b2f8175158fabf')
roles=read(Path('docs/research/r38-r1/a01/final-research-contract.json'),'d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0')
ts={t['id']:t for t in dag['tasks']};assert len(ts)==23
def edges(ts):return {(d['task'],k,d['mode']) for k,t in ts.items() for d in t['dependencies']}
old=edges(ts);assert len(old)==53
assert all({(d['task'],d['mode']) for d in ts[k]['dependencies']}=={(d['task'],d['mode']) for d in pack[k]['dependency_modes']} for k in ts)
r=roles['rows'];assert len(r)==254 and len({x['group'] for x in r})==254
f=[x for x in r if x['role']=='fit'];e=[x for x in r if x['role']!='fit'];assert len(f)==110 and len(e)==144
assert all(x['train_allowed'] and not x['protected'] and x['allowed_use']=='HISTORICAL_RESEARCH_TRAIN_ONLY' and x['source_corpus']=='ALT' for x in f)
assert all(not x['train_allowed'] and not x['protected'] and x['allowed_use']=='INTERNAL_NONTRAINING_RESEARCH_EVALUATION' for x in e)
assert collections.Counter(x['direction'] for x in f)=={'zh-my':55,'my-zh':55}
assert collections.Counter(x['role'] for x in e)=={'fresh':64,'retention':32,'pilot':16,'calibration':16,'selection':16}
assert roles['scope']['tier']=='LIMITED_INTERNAL_RESEARCH_ONLY'
new=copy.deepcopy(ts)
core=copy.deepcopy(ts['A02'])
core.update(id='A02C',title='已有语料限定机制验证资格',dependencies=[{'task':'R00','mode':'POSITIVE'},{'task':'A01','mode':'POSITIVE'}],branch='task/r38-r2-a02c',write_set=['docs/research/r38-r2/a02c/','scripts/r38_r2/a02c/','tests/r38_r2/a02c/'],deliverable='Bind existing exact ALT110 and unchanged 144 internal evaluation-only roles; verify prior accepted active binding and current authority, measured historical/group isolation, source rights and role integrity; zero new data.',acceptance='CORE_RESEARCH_ONLY positive after actual independent exact result acceptance; HOLD if current authority, prior final acceptance/merge, actual role binding, measured isolation or permitted nontraining eval use is missing; no new data or waiver of existing controls. No model execution in A02C.')
new['A02C']=core
for k in ('L01','N01','M01'):
 for d in new[k]['dependencies']:
  if d['task']=='A02':d['task']='A02C'
new['N02']['dependencies'].append({'task':'A02','mode':'POSITIVE'})
new['Z01']['dependencies'].append({'task':'A02C','mode':'TERMINAL_ONLY'})
after=edges(new)
removed=old-after;added=after-old
assert removed=={('A02',k,'POSITIVE') for k in ('L01','N01','M01')}
assert added=={('A02C',k,'POSITIVE') for k in ('L01','N01','M01')}|{('R00','A02C','POSITIVE'),('A01','A02C','POSITIVE'),('A02','N02','POSITIVE'),('A02C','Z01','TERMINAL_ONLY')}
assert len(new)==24 and len(after)==57
for k,t in ts.items():
 assert {a:b for a,b in t.items() if a!='dependencies'}=={a:b for a,b in new[k].items() if a!='dependencies'}
assert all(core['cap'][k]==0 for k in ('candidate_arms','optimizer_steps_all_arms','new_free_generation_requests'))
def anc(k,path=()):
 assert k not in path
 return set().union(*({d['task']}|anc(d['task'],path+(k,)) for d in new[k]['dependencies'])) if new[k]['dependencies'] else set()
for k in new:anc(k)
for k in ('L01','N01','M01'):
 assert 'A02C' in anc(k) and 'A01' in anc(k) and 'A02' not in anc(k)
for k in ('N02','N03','N04','N05','C01','C02','C03','C04','M02','P01','J01','F01','Q01','Q02','Z01'):
 assert 'A02' in anc(k),k
assert sum(t['cap']['optimizer_steps_all_arms'] for t in new.values())==dag['totals']['optimizer_steps_ceiling']==19400
assert sum(t['cap']['new_free_generation_requests'] for t in new.values())==dag['totals']['new_free_generation_requests_ceiling']==9358
rules={
 'A02C':'Read and verify active prior R1 result acceptance and current scoped rights before positive; no authority inferred from pending manifest, owner conversation or synthetic review. A01 actual positive native acceptance+merge required. Metadata-only zero model/new data.',
 'L01':'Only ALT110 fit; existing calibration/selection evaluation-only if exact current authority verified; no gradient, learned threshold/gate fitting, lookup-table population or target construction from eval. All original matched controls, per-direction held selection, quality/severe-error/cost gates unchanged; insufficient evidence HOLD. L02 inherits this restriction.',
 'N01':'Only ALT110 content under verified fit rights, <=3 original index families, no new raw sources. Cal eval-only, no table fitting or target leak. Original useful support, parity and ambiguity gates unchanged; insufficient support HOLD, not positive.',
 'M01':'Only existing fit diagnostics and actual eligible N01 memory evidence if available; absent positive policy signal HOLD or scoped NO_GO per original rule. No new adaptive policy or deployment authorization.',
 'N02':'Explicit positive A02 expansion prerequisite added; original S1/S2/S3, rights, verified teacher correctness, no leakage and caps unchanged. Any index/corpus expansion must bind actual admitted sources and existing allowed budget in its approved JIT, never silently swap N01 artifacts.',
 'all':'All existing 144 eval-only groups retain exact roles; no access to fresh/retention for tuning, final/native200/#13 access remains blocked; no new teacher call authorization. A02 remains HOLD, FT120 76 provisional semantic candidates/44 hold/0 admitted. No synthetic raw may enter core lane. Product scope, full L2/quality/resource thresholds, T01 result and negative history unchanged. No original cap reset or transfer. No positive receipt from static checks.'}
write(out/'proposed-delta.json',dict(status='PROPOSED_NOT_ACTIVE',base='70cc7777dbdd42eb56cca0200b430b8fa8ccf837',base_tree='3defc58806d2d4fd0da9c8947f20639a61e825e2',original_dag_sha256='dedd690fe10c22d534fbd4fa57013e69b131a727b96e907796eb81ff22b47fdd',old_nodes=23,old_edges=53,proposed_nodes=24,proposed_edges=57,removed_edges=sorted(removed),added_edges=sorted(added),new_task=core,affected_dependencies={k:new[k]['dependencies'] for k in ('L01','N01','M01','N02','Z01')},role_contract_sha256='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0',rules=rules,activation_requires=['Owner approval of exact design delta','Independent scoped design acceptance','Controller active Product/L2/DAG overlay freeze and native graph forward/reverse readback, 24 nodes/57 edges, no duplicate claims','Exact A01 actual final independent acceptance and integration','Exact A02C JIT/Claim, active prior role/right receipts, actual qualification and independent acceptance','Exact successor JIT/resource/authorization gates']))
write(out/'author-preflight.json',dict(status='PASS_STATIC_PROSPECTIVE_NOT_ACTIVATION',base_nodes=23,base_edges=53,proposed_nodes=24,proposed_edges=57,acyclic=True,unchanged_existing_non_dependency_fields=23,fit_groups=110,eval_groups=144,optimizer_cap=19400,generation_cap=9358,new_data_admitted=0,new_model_requests=0,limitations='Only static graph/metadata checks, not actual native readback of proposed edges, A01 acceptance, rights recertification, or A02C positive qualification.'))
print('STATIC_PASS',len(new),len(after),'unchanged caps and protected expansion dependencies')
