"""R37 train-only reuse inventory, not an admission or license determination."""
import pathlib as P,json,hashlib as H,collections as C,statistics as S,unicodedata
def sha(b):return H.sha256(b).hexdigest()
def pin(p,h):
 b=p.read_bytes();assert sha(b)==h,str(p);return b
def lines(b):return [json.loads(l) for l in b.splitlines()]
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).split()).casefold()
def main():
 r=P.Path.home()/'.cache/mt-pruning';a=r/'r31-scale-training-v1';f=a/'risk-frozen-v1/dataset-frozen'
 m=json.loads(pin(f/'dataset-manifest.json','b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d'))
 payload={}
 for n,v in m['files'].items():
  b=pin(f/n,v['sha256']);assert len(b)==v['bytes']
  if n.startswith('train'):payload[n]=b
 rights=json.loads(pin(a/'owner-rights-wave01.json',m['rights_sha256']))
 admission=json.loads(pin(a/'risk-frozen-v1/admission.json','5510169a59d5748bbd08639d6b3e6fa567da6c2471897bedce9deb03091656c2'))
 source=lines(pin(a/'scale-input.jsonl',rights['candidate_source_sha256']));assert len(source)==4000
 src={x['id']:x for x in source};assert len(src)==4000
 train=lines(payload['train.jsonl']);lineage=lines(payload['train-lineage.jsonl']);assert len(train)==len(lineage)==2000
 # Conservative exclusion of all source identities in two known mechanism plans,
 # even fit roles. This is intentionally NOT a complete all-history audit.
 pp=r/'r32-capability-recovery-v2/ngram-fusion-structure-v1/plan.json';ph='f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87'
 lp=r/'r35-wave01-functional-v1/result.json';lh='ea03ac0a46628ecb32a5003c6868aed08a58d095c7c643f6be91640a103a64fd'
 plan=json.loads(pin(pp,ph));loop=json.loads(pin(lp,lh))
 excluded={x['id'] for x in plan['rows']}|{x['id'] for x in loop['source_roles']}
 excluded_groups={x['group'] for x in plan['rows']}|excluded
 # Do not inspect historical dev references, only hash their files above.
 rows=[];seen=set();norm_seen=set()
 for t,x in zip(train,lineage):
  i=x['id'];assert i not in seen;seen.add(i)
  assert all(t[k]==x[k] for k in ('id','article','direction','input_ids','response_start'))
  assert sha(x['source'].encode())==x['source_sha256'] and sha(x['target'].encode())==x['target_sha256']
  s=src[i];assert s['direction']==x['direction']
  ids=t['input_ids'];n=t['response_start'];assert 0<n<len(ids)<=512 and ids[-1]==120025
  source_exact=s['source']==x['source']
  provider=x['teacher'];target_exact=None if provider=='k128' else s['candidates'][provider]['target']==x['target']
  tier=x['review_evidence']['kind']
  reasons=[]
  if i in excluded or x['article'] in excluded_groups:reasons.append('KNOWN_MECHANISM_SOURCE')
  if len(ids)-n>384:reasons.append('R37_RESPONSE_LENGTH')
  if not source_exact:reasons.append('SOURCE_NOT_EXACT_IN_RAW')
  if target_exact is False:reasons.append('EXTERNAL_TARGET_NOT_EXACT_IN_RAW')
  sl,tl=x['direction'].split('-');keys={(sl,norm(x['source'])),(tl,norm(x['target']))}
  if keys&norm_seen:reasons.append('WITHIN_TRAIN_NORMALIZED_COLLISION')
  norm_seen|=keys
  rows.append(dict(id=i,article=x['article'],direction=x['direction'],domain=x['domain'],length_group=x['length_group'],teacher=provider,tier=tier,tokens=len(ids),response_tokens=len(ids)-n,source_sha256=x['source_sha256'],target_sha256=x['target_sha256'],token_sha256=sha(json.dumps(ids,separators=(',',':')).encode()),source_exact=source_exact,external_target_exact=target_exact,exclusions=reasons))
 assert C.Counter(z['direction'] for z in rows)=={'zh-my':1000,'my-zh':1000}
 pool=[x for x in rows if not x['exclusions']]
 strong=[x for x in pool if x['tier'] in ('DIRECT_DIAGNOSTIC','DIRECT_TARGETED_RISK_DIAGNOSTIC','PRIOR_STRICT_SEMANTIC_SCREEN_CORROBORATED')]
 def stats(v):
  return {d:{'rows':len(w),'tokens':sum(x['tokens'] for x in w),'response_tokens':sum(x['response_tokens'] for x in w),'providers':dict(C.Counter(x['teacher'] for x in w)),'tiers':dict(C.Counter(x['tier'] for x in w)),'domains':dict(C.Counter(x['domain'] for x in w)),'median_response':S.median(x['response_tokens'] for x in w) if w else None} for d in ('zh-my','my-zh') for w in [[x for x in v if x['direction']==d]]}
 # Nested, source-domain round-robin, deterministic hash within domain.
 # No outcome ranking, target edits, new semantic or license claim.
 order={}
 for d in ('zh-my','my-zh'):
  groups=C.defaultdict(list)
  for x in strong:
   if x['direction']==d:groups[x['domain']].append(x)
  for v in groups.values():v.sort(key=lambda x:sha(('R37-R31-fit-reuse-v1:'+x['id']).encode()))
  out=[]
  while groups:
   for k in sorted(list(groups)):
    out.append(groups[k].pop(0))
    if not groups[k]:del groups[k]
  assert len(out)>=128;order[d]=out[:128]
 proposals={}
 for n in (32,64,128):
  selected=order['zh-my'][:n]+order['my-zh'][:n]
  assert len({x['article'] for x in selected})==2*n
  proposals[str(n)]={'stats':stats(selected),'ids':{d:[x['id'] for x in order[d][:n]] for d in order},'within_current_group_cap':True}
 out={'status':'ACTUAL_R31_REUSE_INVENTORY_NOT_R37_ADMISSION','pins':{'dataset_manifest':sha((f/'dataset-manifest.json').read_bytes()),'dataset_files':m['files'],'rights':m['rights_sha256'],'admission':'5510169a59d5748bbd08639d6b3e6fa567da6c2471897bedce9deb03091656c2','source':rights['candidate_source_sha256'],'known_mechanism_plan':ph,'known_loop_result':lh},'historical_source_groups':len(src),'historical_train':stats(rows),'known_excluded_id_union':len(excluded),'excluded_reason_counts':dict(C.Counter(k for x in rows for k in x['exclusions'])),'bounded_pool':stats(pool),'stronger_historical_evidence_pool':stats(strong),'proposals':proposals,'candidate_records':[x for d in order for x in order[d]],'formal_r37_admitted':0,'limits':['All Wave01 sources originally Gemini-generated per historical receipt; switching target teacher does not remove source license dependency. Owner attestation verified; exact applicable service/product terms not established. R37 concrete permission remains HOLD.','Historical R31 risk admission is exact research pilot, not independent human gold or automatic R37 transfer. Reuse accepted evidence, only delta eligibility and known errors. K128 targets historical lineage/hash checked, not rejoined native journals in this inventory.','Excluded two named mechanism plans conservatively, not exhaustive prior roles/near/variant/independent #13 custody. Historical dev400 hashes only; no dev source or label used. No new training, no held labels, no evaluation outputs used to rank.','Nested 64/128/256 total source-group proposals are alternative capacity illustrations inside existing group cap, not sequential new arms or frozen schedule. Actual matched budget, target weighting, teacher permissions, role exclusions and independent custody required. No scale expansion or new data generation.']}
 print(json.dumps(out,sort_keys=True,ensure_ascii=False))
if __name__=='__main__':main()
