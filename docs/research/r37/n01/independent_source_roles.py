"""Freeze a metadata-only proposed article split, not an independent eligibility panel.
No text inspection or retrieval-hit selection. Custodian must independently audit
history/near duplicates/rights before any source enters a frozen source panel."""
import hashlib as H,json,pathlib as P,sys
def sha(p):return H.sha256(p.read_bytes()).hexdigest()
def key(a):return H.sha256(('R37-N01-PROPOSED-ROLES-v1:'+a).encode()).hexdigest()
def build(root,index,audit):
 r=P.Path(root);i=P.Path(index);a=P.Path(audit);old=json.loads(a.read_text())
 assert sha(i)==old['history_index_sha256']=='bc9594b4ef1999c19a189276ff197dc811ca9a709f6feb2e2a884256013e13ff'
 m=json.loads((r/'candidate-manifest.json').read_text())
 for name in ('train-candidates.jsonl','dev-candidates.jsonl'):
  assert sha(r/name)==m['files'][name]['sha256']
 h=json.loads(i.read_text());prior=set().union(*(set(v['articles']) for v in h['historical_files'].values()))
 exposed={json.loads(l)['article'] for n in ('train-candidates.jsonl','dev-candidates.jsonl') for l in (r/n).open()}
 remaining=set(h['official_train_article_ids'])-prior-exposed
 assert len(remaining)==286
 assert H.sha256(('\n'.join(sorted(remaining))+'\n').encode()).hexdigest()==old['remaining_article_id_commitment_sha256']
 seq=sorted(remaining,key=key); roles={};off=0
 # 32 ordinary source groups each, plus 16 distinct candidate articles per
 # direction for independent challenge construction; not all challenge candidates
 # necessarily contain a legitimate ambiguity or unrelated negative.
 for role,qty in [('ordinary_zh-my',32),('ordinary_my-zh',32),('challenge_pool_zh-my',16),('challenge_pool_my-zh',16)]:
  roles[role]=seq[off:off+qty];off+=qty
 roles['unassigned_reserve']=seq[off:]
 all_ids=[v for ar in roles.values() for v in ar]
 assert len(all_ids)==len(set(all_ids))==286 and not set(all_ids)&(prior|exposed)
 return {'status':'PROPOSED_METADATA_ONLY_CUSTODY_HOLD','audit_sha256':sha(a),'history_index_sha256':sha(i),'selection':'sort SHA256 of R37-N01-PROPOSED-ROLES-v1:article; preassign across both directions; no source/target or hit inspection','article_roles':roles,'counts':{k:len(v) for k,v in roles.items()},'ordinary_sentence_rule':'After independent all-history/rights/overlap clearance, choose one original sentence ID per article by SHA256(R37-N01-ordinary-v1:original_id), lowest eligible hash. Eligibility exclusions only by prior identity, data legality, valid source, no near duplicates; never by memory match or outcome. Freeze exact source hashes before gate; article replacement only from preassigned reserve, independently logged before outputs. No cross-role article/variant/reverse overlap.','challenge_rule':'Independent reviewer constructs at least 8 actual ambiguous/unrelated cases per direction from separate challenge pools, freezes source and candidate/expected reject before gate; do not require ordinary coverage via targeted challenges. If insufficient, HOLD rather than fabricate.','hold':['All-history identity and near-duplicate/reverse exclusion beyond eight known files not verified','Independent source meaning reviewer and #13 custodian nonoverlap commitment not yet established','No exact sentence panel or labels created; no fit or calibration training admitted','Fixed 12 seed inventory is provisional; actual source sense and complete unit boundaries must be independently checked before any gate. No seed expansion or tuning on proposed ordinary groups.']}
if __name__=='__main__':
 x=build(*sys.argv[1:4]);P.Path(sys.argv[4]).write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n');print(x['status'],x['counts'])
