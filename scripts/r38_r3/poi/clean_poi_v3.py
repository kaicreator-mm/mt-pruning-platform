#!/usr/bin/env python3
"""E4 V3: reconcile candidate aliases, repair candidate inventories, validate context and translation flags. Never grants training rights."""
import argparse,collections as C,hashlib,json,re,unicodedata as U
from pathlib import Path

def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):
 with p.open(encoding='utf-8') as f:return [json.loads(l) for l in f if l.strip()]
def norm(s):return ' '.join(U.normalize('NFC',s).replace('\u200b','').replace('\ufeff','').split())
def key(s):return norm(s).casefold()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def dump(p,rows):
 with p.open('x',encoding='utf-8') as f:
  for x in rows:f.write(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
def check(p):
 for l in (p/'SHA256SUMS').read_text().splitlines():
  h,n=l.split(maxsplit=1);assert sha((p/n.lstrip('*')).read_bytes())==h,n

def main():
 a=argparse.ArgumentParser();a.add_argument('--v1',type=Path,required=True);a.add_argument('--v2',type=Path,required=True);a.add_argument('--out',type=Path,required=True);z=a.parse_args();v1,v2,o=z.v1,z.v2,z.out;check(v1);check(v2);o.mkdir(exist_ok=False)
 E={e['entity_id']:e for p in sorted(v1.glob('entities.*.jsonl')) for e in load(p)};assert len(E)==30000
 R={r['entity_id']:r for p in ('priority950.review.jsonl','remaining29050.review.jsonl') for r in load(v2/p)};assert set(R)==set(E)
 P=load(v2/'priority950.review.jsonl');assert len(P)==950
 old=[x for p in sorted(v1.glob('aliases.*.jsonl')) for x in load(p)];assert len(old)==len({x['alias_id'] for x in old})==134219
 v2a={x['alias_id']:x for x in load(v2/'aliases.normalized_review.jsonl')};assert set(v2a)=={x['alias_id'] for x in old}
 miss=load(v2/'embedded_alias.unresolved.jsonl');assert len(miss)==25404
 idx=C.defaultdict(set); A=C.defaultdict(list); updates=[]; generated=[]; seen=set(); original_keys={(x['entity_id'],x['lang'],key(x['alias_text'])) for x in old}; em={i:{key(x) for x in e['aliases']} for i,e in E.items()}; flags=C.Counter()
 # Keep every original row; stale unverified aliases remain searchable for ambiguity, never active translation mappings.
 for x in old:
  i,l,t=x['entity_id'],x['lang'],norm(x['alias_text']);e=E[i];k=(i,l,key(t));idx[(l,key(t))].add(i);A[i].append(x)
  stale=l=='zh' and not x['verified'] and key(t)!=key(e['zh_name']) and key(t) not in em[i]
  status='REFERENCE_ONLY' if e['source_id']=='SRC-GOOGLE-MAPS' or x['source_id']=='SRC-GOOGLE-MAPS' else 'STALE_UNVERIFIED_EXCLUDED_FROM_ACTIVE_LOOKUP' if stale else 'ORIGINAL_CANDIDATE'
  if stale:flags['stale_unverified']+=1
  if status!='ORIGINAL_CANDIDATE':updates.append(dict(alias_id=x['alias_id'],entity_id=i,disposition=status,training_eligible=False))
 for i,e in E.items():
  for l in ('my','en','zh'):idx[(l,key(e[l+'_name']))].add(i)
 for m in miss:
  i,l,t=m['entity_id'],m['lang'],norm(m['text']);e=E[i];k=(i,l,key(t));assert k not in original_keys and k not in seen and key(t) in em[i];seen.add(k);idx[(l,key(t))].add(i)
  canonical=key(t)==key(e[l+'_name']);assert canonical==m['canonical_match'];aid='V3-EMB-'+sha(('|'.join(k)).encode())[:24]
  status='REFERENCE_ONLY' if e['source_id']=='SRC-GOOGLE-MAPS' else 'CANONICAL_ENTITY_CLAIM_UNVERIFIED' if canonical else 'EMBEDDED_VARIANT_UNVERIFIED'
  generated.append(dict(alias_id=aid,entity_id=i,lang=l,text=t,disposition=status,canonical_match=canonical,entity_zh_verified_claim=e['zh_verified'],source_id=e['source_id'],source_record_id=e['source_record_id'],provenance=m['provenance'],origin='DERIVED_FROM_EXISTING_ENTITY_FIELD_NOT_NEW_TRANSLATION',training_eligible=False,independent_verified=False))
 assert len(generated)==len({x['alias_id'] for x in generated})==25404 and not set(v2a).intersection(x['alias_id'] for x in generated)
 for x in generated:x['surface_entity_count']=len(idx[(x['lang'],key(x['text']))])
 dump(o/'aliases.reconciled_candidates.jsonl',generated);dump(o/'aliases.original_disposition_delta.jsonl',updates)
 # Resolve inventories against ALL names (even stale and reference-only), not only the active candidate dictionary.
 D=load(v2/'disambiguation.review.jsonl');T=load(v2/'translations.review.jsonl');assert len(D)==1195 and len(T)==416
 par={i:i for i in E}
 def find(i):
  while par[i]!=i:par[i]=par[par[i]];i=par[i]
  return i
 def union(ids):
  ids=sorted(set(ids));
  for i in ids[1:]:par[find(i)]=find(ids[0])
 for g in load(v2/'split_groups.unassigned.jsonl'):union(g['entity_ids'])
 for g in load(v2/'qid_collisions.review.jsonl'):union(g['entity_ids'])
 for ids in idx.values():union(ids)
 # Duplicate source record IDs may be erroneous; join only for split isolation, not identity merge.
 sr=C.defaultdict(set)
 for i,e in E.items():
  if e['source_record_id']:sr[(e['source_id'],e['source_record_id'])].add(i)
 for ids in sr.values():union(ids)
 # Exact explicit English state/township context, matching a complete paired template, not substring name guessing.
 ctx_pattern=re.compile(r'^\s*([A-Za-z][A-Za-z ()\-]+?)၊\s*([A-Za-z][A-Za-z ()\-]+?)\s+မြို့နယ်(?:အတွင်းရှိ|ရှိ)')
 dx=[]
 for d in D:
  ids=set(d['candidate_entity_ids']);exact=idx.get((d['lang'],key(d['surface_form'])),set());full=ids|exact;union(full)
  matches=[];m=ctx_pattern.match(d['context_text']);exp=d['expected_entity_id'];act=d['expected_action']
  if m:
   s,t=map(key,m.groups());matches=sorted(i for i in full if key(E[i]['admin_hierarchy'].get('state_region',''))==s and key(E[i]['admin_hierarchy'].get('township',''))==t)
  if act=='COMMON_WORD':status='COMMON_WORD_SEMANTIC_REVIEW'
  elif act=='ABSTAIN_NEED_CONTEXT':status='ABSTENTION_INVENTORY_SUPPORTED' if len(exact)>=2 and not m else 'ABSTENTION_REVIEW'
  elif m and len(matches)==1 and matches[0]==exp and exp in exact:status='EXPLICIT_CONTEXT_STRUCTURALLY_SUPPORTED'
  elif m and len(matches)>1:status='CONTEXT_INSUFFICIENT_MULTIPLE_MATCHES'
  elif m:status='EXPLICIT_CONTEXT_CONFLICT_OR_SURFACE_MISSING'
  else:status='SEMANTIC_CONTEXT_REVIEW'
  dx.append(dict(disambiguation_id=d['disambiguation_id'],original_candidate_ids=sorted(ids),expanded_candidate_ids=sorted(full),exact_surface_ids=sorted(exact),added_candidate_ids=sorted(full-ids),explicit_context=m.groups() if m else None,context_matches=matches,original_action=act,original_expected_entity_id=exp,disposition=status,contains_reference_only=any(E[i]['source_id']=='SRC-GOOGLE-MAPS' for i in full),original_flags=d['cleaning_v1']['flags'],training_eligible=False,semantic_verified=False))
 groups=C.defaultdict(list)
 for i in sorted(E):groups[find(i)].append(i)
 gmap={i:'POI-V3-'+sha('|'.join(ids).encode())[:16] for ids in groups.values() for i in ids}
 for x in dx:
  gs={gmap[i] for i in x['expanded_candidate_ids']};assert len(gs)==1;x['group_id']=gs.pop()
 dump(o/'disambiguation.expanded_review.jsonl',dx);dump(o/'split_groups.unassigned.jsonl',(dict(group_id=gmap[ids[0]],entity_ids=ids,split='UNASSIGNED') for ids in sorted(groups.values(),key=lambda a:a[0])))
 # Priority dictionary: aliases per entity, ambiguity retained, no evidence substitution.
 gd=C.defaultdict(list)
 for x in generated:gd[x['entity_id']].append(x)
 pd=[]
 for r in P:
  i=r['entity_id'];e=E[i];new=gd[i];legacy=[x for x in A[i] if x['lang']=='zh' and x['verified'] and key(x['alias_text']) not in em[i] and key(x['alias_text'])!=key(e['zh_name'])]
  f=list(r['flags']);q=r['claimed_qids'];
  if any(x['canonical_match'] for x in new):f.append('CANONICAL_ALIAS_GAP_REPAIRED_CANDIDATE_ONLY')
  if legacy:f.append('VERIFIED_CLAIM_LEGACY_ALIAS_REQUIRES_REVIEW')
  pd.append(dict(entity_id=i,names=r['names'],category=r['category'],admin_hierarchy=r['admin_hierarchy'],source_id=r['source_id'],source_record_id=r['source_record_id'],source_url=r['source_url'],claimed_qids=q,group_id=gmap[i],v2_bucket=r['bucket'],flags=sorted(set(f)),new_candidate_alias_ids=[x['alias_id'] for x in new],legacy_zh_alias_review_ids=[x['alias_id'] for x in legacy],context_required=any(len(idx[(l,key(t))])>1 for l,t in r['names'].items()),source_verification=r['source_status'],rights=r['rights_status'],training_eligible=False,independent_bilingual_verified=False))
 dump(o/'priority950.reconciled.jsonl',pd)
 # Explicit source-ID check queue, consolidated by source and ID, with all priority rows accounted for.
 req=C.defaultdict(list)
 for x in pd:req[(x['source_id'],x['source_record_id'])].append(x['entity_id'])
 dump(o/'priority_source_review_queue.jsonl',(dict(source_id=s,source_record_id=r,entity_ids=sorted(ids),verification='ROW_NOT_INDEPENDENTLY_CONFIRMED') for (s,r),ids in sorted(req.items())))
 # Translation review: targeted manual reading of numeric flags in prior output. No rewriting references.
 numeric_equal={'E4-EX-0004','E4-EX-0010','E4-EX-0015','E4-EX-0033','E4-EX-0074','E4-EX-0095','E4-EX-0053','E4-EX-0055','E4-EX-0059','E4-EX-0063','E4-EX-0069','E4-EX-0076','E4-EX-0079','EX-E4-002-0060','EX-E4-002-0061','EX-E4-002-0062','EX-E4-002-0063','EX-E4-002-0064','EX-E4-002-0099','EX-E4-002-0323'}
 # 0095 has equal numeric value but omits the Thailand-border connection; 0010 adds tomorrow; 0015 is incorrect entity binding.
 severe={'E4-EX-0010':'TARGET_ADDS_TOMORROW','E4-EX-0095':'TARGET_OMITS_MYANMAR_THAILAND_BORDER_LINK','E4-EX-0015':'ENTITY_ADMIN_BINDING_CONFLICT'}
 tx=[]
 for t in T:
  i=t['entity_id'];f=set(t['cleaning_v1']['flags']);eid=t['example_id'];
  nr='EQUIVALENT_NUMBER_VALUE_MANUAL_REVIEW' if eid in numeric_equal else 'NOT_FLAGGED'
  if eid in numeric_equal:assert 'NUMERAL_MISMATCH_REVIEW' in f
  errs=[severe[eid]] if eid in severe else []
  for k in ('WEEKEND_ADDITION_REVIEW','BOAT_ADDITION_REVIEW','LODGING_TEMPLATE_NON_HOTEL_REVIEW'):
   if k in f:errs.append(k)
  stat='REFERENCE_ONLY' if R[i]['bucket']=='reference_only' else 'SEMANTIC_ERROR_HOLD' if errs else 'PRIORITY_SEMANTIC_REVIEW' if t['cleaning_v2']['bucket']=='priority_semantic_review' or (eid in numeric_equal and R[i]['bucket']=='priority_dictionary_candidate' and f<={'NUMERAL_MISMATCH_REVIEW','SOURCE_RIGHTS_NOT_INDEPENDENTLY_CONFIRMED'}) else 'HOLD'
  tx.append(dict(example_id=eid,entity_id=i,group_id=gmap[i],direction=t['direction'],number_review=nr,semantic_error_flags=errs,disposition=stat,original_flags=sorted(f),training_eligible=False,semantic_verified=False))
 dump(o/'translations.review_delta.jsonl',tx)
 assert len({x['example_id'] for x in tx})==416 and len({x['disambiguation_id'] for x in dx})==1195
 report=dict(scope='CANDIDATE_RECONCILIATION_AND_FULL_CONTEXT_INVENTORY_V3',priority_processed=len(pd),original_aliases=len(old),missing_aliases_indexed=len(generated),missing_canonical=sum(x['canonical_match'] for x in generated),missing_variant=sum(not x['canonical_match'] for x in generated),new_candidate_status=dict(C.Counter(x['disposition'] for x in generated)),stale_unverified_aliases=flags['stale_unverified'],priority_alias_gap_entities=sum(bool(x['new_candidate_alias_ids']) for x in pd),priority_context_required=sum(x['context_required'] for x in pd),priority_source_review_keys=len(req),disambiguation_processed=len(dx),disambiguation_expanded=sum(bool(x['added_candidate_ids']) for x in dx),disambiguation_added_links=sum(len(x['added_candidate_ids']) for x in dx),disambiguation_dispositions=dict(C.Counter(x['disposition'] for x in dx)),translations_processed=len(tx),numeral_false_positive_reviewed=sum(x['number_review']!='NOT_FLAGGED' for x in tx),translation_semantic_flags=sum(bool(x['semantic_error_flags']) for x in tx),translation_dispositions=dict(C.Counter(x['disposition'] for x in tx)),groups=len(groups),largest_group=max(map(len,groups.values())),source_collision_keys=sum(len(s)>1 for s in sr.values()),training_admitted=0,split_assigned=0,external_workbook='official smaller administrative workbook link located, download unavailable; no row validation',input_v1_manifest_sha256=sha((v1/'SHA256SUMS').read_bytes()),input_v2_manifest_sha256=sha((v2/'SHA256SUMS').read_bytes()))
 write(o/'report.json',report);write(o/'verification.json',dict(status='PASS',original_entity_count=len(E),all_entities_in_groups=len(gmap)==30000,all_original_alias_ids_preserved_by_delta=True,new_ids_unique=True,missing_keys_accounted_for=len(seen)==len(miss),disambiguation_original_candidates_preserved=all(set(x['original_candidate_ids'])<=set(x['expanded_candidate_ids']) for x in dx),all_disambiguation_candidates_grouped=True,training_admitted=0,independent_bilingual_verification=False));print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
