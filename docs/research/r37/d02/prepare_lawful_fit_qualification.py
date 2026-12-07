"""Exact candidate handoff for independent fit qualification, not an admission."""
import collections as C,hashlib as H,json,pathlib as P,sys
def sha(p):return H.sha256(P.Path(p).read_bytes()).hexdigest()
def read(p,h):
 assert sha(p)==h,p
 return json.loads(P.Path(p).read_text())
def build(human,native,roles,audit):
 a=read(human,'df289a42abfbca78b105e9a91eee4d8c1c2886b3a7dd29ca5d5b633505a9bc19')['rows']
 b=read(native,'3bead85872d7c804b580486884c5a02a3d1b29d57c1f2143ced1ab06107b776f')['rows']
 role=read(roles,'3ac57727d95379f02ed6c2fe47a540307dc0ee8d585d355b9925cd4eae77ee33')
 hist=read(audit,'b75fa6f81b941526475658aabae4c653568d918db2093f56d9652605627d8958')
 reserved={i for v in role['article_roles'].values() for i in v}
 assert len(reserved)==286 and not any(hist['reserved_role_matches'].values())
 all_human_articles={x['article'] for x in a}
 assert len(all_human_articles)==152 and len(b)==277
 def key(x):return H.sha256(('R37-independent-fit-qualification-v1:'+x['id']).encode()).hexdigest()
 def record(x,kind):
  human=kind=='ALT_HUMAN_REFERENCE'
  return {'id':x['id'],'article':x['article'],'direction':x['direction'],'target_kind':kind,'source_sha256':x['source_sha256'],'target_sha256':x['reference_sha256'] if human else x['teacher_text_sha256'],'human_reference_sha256':x['reference_sha256'],'token_record_sha256':x['token_record_sha256'] if human else x['token_sha256'],'tokens':x['tokens'],'response_tokens':x['response_tokens'],'evidence':x['receipt'] if human else 'R30 actual native inventory: exact source/reference/journal/prompt/teacher suffix; historical automatic rules only','qualification':'PENDING_INDEPENDENT'}
 primary=[];reserve=[];counts={}
 for dr in ('zh-my','my-zh'):
  h=sorted([x for x in a if x['direction']==dr and x['disposition']=='PROVISIONAL_ACCEPT'],key=key)
  n=sorted([x for x in b if x['direction']==dr and x['article'] not in all_human_articles and not x['exclusions'] and x['exact_teacher_token_suffix']],key=key)
  assert len(h)==(35 if dr=='zh-my' else 32)
  assert len(n)==(62 if dr=='zh-my' else 83)
  k=64-len(h)
  primary += [record(x,'ALT_HUMAN_REFERENCE') for x in h]+[record(x,'LOCAL_K128_ALT_DISTILLATION') for x in n[:k]]
  reserve += [record(x,'LOCAL_K128_ALT_DISTILLATION') for x in n[k:]]
  counts[dr]={'primary':64,'human_prior_provisional':len(h),'native_pending_semantic':k,'native_reserve':len(n)-k}
 allrows=primary+reserve
 assert len(primary)==128 and len(reserve)==84
 assert len({x['article'] for x in allrows})==len(allrows)==212
 assert not reserved&{x['article'] for x in allrows}
 assert all(0<x['response_tokens']<=384 and x['tokens']<=512 for x in allrows)
 return {'status':'READY_EXACT_INDEPENDENT_QUALIFICATION_HANDOFF_NOT_ADMITTED','role':'TRAIN_ONLY','primary':primary,'ordered_reserve':reserve,'counts':counts,'primary_source_groups':128,'reserve_source_groups':84,'formal_admitted':0,'known_reserved_article_overlap':0,'source_selection_rule':'All 67 earlier provisional human positives, plus 61 local K128 candidates from entirely distinct articles outside all152 previous human prescreen groups; deterministic sha order per direction; no known exclusion, no new generated target. Reserve order fixed before semantic inspection.','source_priority':'Use ALT+local K128 as immediate qualification path; keep Wave01 intact pending specific service permission, do not consume it. The 128 earlier Wave01 schedule is invalid and not reused.','data_pins':{'human_registry':sha(human),'native_inventory':sha(native),'role_proposal':sha(roles),'extended_audit':sha(audit)},'review_contract':{'minimum_independent_pass_per_direction':32,'target_per_direction':64,'requirements':['Review exact source and chosen target, with fact/quantity/entity/role/negation/completeness checks; reuse earlier row-specific evidence when sufficient and record exact hashes. No assumption teacher output is gold.','Actual ACCEPT/HOLD/REJECT per chosen target with independent reviewer identity, evidence and reason; no generated corrections. Verify applicable ALT provenance/attribution and local model license.','Full available history role and near/reverse/variant exclusions with exact scope; never claim unverified private nonoverlap. Consume reserve only after actual pre-output rejection/hold, in fixed order, no source group repeated.','No reserved common evaluation, N01 eligibility, native200 or #13 content opened by optimizer. Separate independent custodian commitment needed.','Select one balanced qualified group count 32–64/dir before outputs, exact schedule rebind from actual token records, resource preflight required. No more speculative schedule or multiple trial sizes.']},'limits':['Primary list is qualification input, not a frozen training set or independent semantic acceptance. Existing 67 labels are provisional.','Known article disjointness is not all-history semantic exclusion. No #13 private custody or extra donor execution authority asserted.','No raw corpus or private material in receipt; no GPU or new teacher inference.']}
if __name__=='__main__':
 x=build(*sys.argv[1:5]);P.Path(sys.argv[5]).write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
 print(x['status'],json.dumps(x['counts'],ensure_ascii=False))
