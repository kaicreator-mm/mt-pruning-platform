"""N01 metadata-only historical exposure audit.
An article not in the known union is NOT proven unexposed.
No held source text/answers, no corpus text published, no eligibility selection."""
import collections as C, hashlib as H, json, pathlib as P, sys
def sha(p):return H.sha256(p.read_bytes()).hexdigest()
def audit(root,history):
 p=P.Path(root);m=json.loads((p/'candidate-manifest.json').read_text())
 assert sha(p/'candidate-manifest.json')=='f65352b81d5cf945284a7e0cca36b0151a85f4c193be2b4498ea06ba2b354676'
 for n in ('train-candidates.jsonl','dev-candidates.jsonl'):assert sha(p/n)==m['files'][n]['sha256']
 def metadata(n):
  return [{k:x[k] for k in ('article','original_id','direction','official_split')} for l in (p/n).open() for x in [json.loads(l)]]
 a=metadata('train-candidates.jsonl');b=metadata('dev-candidates.jsonl')
 assert len(a)==2400 and len(b)==500
 hist=json.loads(P.Path(history).read_text())
 official=set(hist['official_train_article_ids']);assert len(official)==1698
 prior=set();ids=set();byfile={}
 for n,v in hist['historical_files'].items():
  old=set(v['articles']);oi=set(v['ids']);prior|=old;ids|=oi
  byfile[n]={k:v[k] for k in ('sha256','rows','unresolved_rows')}
  byfile[n].update(article_count=len(old),original_id_count=len(oi),overlapping_candidate_articles=len(old&{x['article'] for x in a}),overlapping_candidate_rows=sum(x['article'] in old for x in a),overlapping_original_ids=sum(x['original_id'] in oi for x in a))
 seen={x['article'] for x in a};dev={x['article'] for x in b}
 assert seen<=official and not seen&dev
 remaining=official-(prior|seen|dev)
 direction={}
 for dr in ('zh-my','my-zh'):
  v=[x for x in a if x['direction']==dr]
  direction[dr]={'candidate_rows':len(v),'known_historical_article_overlap_rows':sum(x['article'] in prior for x in v),'known_historical_original_overlap_rows':sum(x['original_id'] in ids for x in v),'rows_not_matched_to_prior_article_metadata':sum(x['article'] not in prior for x in v)}
 return {'status':'ACTUAL_PARTIAL_EXPOSURE_AUDIT_NOT_ELIGIBILITY','history_index_sha256':sha(P.Path(history)),'official_train_index_sha256':hist['official_train_index_sha256'],'prior_files':byfile,'prior_union_articles':len(prior),'prior_union_original_ids':len(ids),'official_train_articles':len(official),'candidate_train_articles':len(seen),'candidate_dev_articles':len(dev),'known_prior_train_article_overlap':len(prior&seen),'remaining_official_train_articles_not_in_known_union':len(remaining),'remaining_article_id_commitment_sha256':H.sha256(('\n'.join(sorted(remaining))+'\n').encode()).hexdigest(),'directions':direction,'limits':['Eight named historical ALT files, not exhaustive all-project exposure; metadata only, no near-duplicate or reverse text proof, no #13 private access or custodian attestation.','All 2400 earlier candidate sources are now exposed to N01 surface inventory, not an unseen eligibility panel. Remaining article count is an upper pool bound, not  verified unexposed or semantic qualification.','Do not use an article in multiple roles/directions as independent groups; require independent source sense and challenge labels before any qualification.','No source or target text published, no new corpus generation, training or inference.']}
if __name__=='__main__':
 r=audit(sys.argv[1],sys.argv[2]);P.Path(sys.argv[3]).write_text(json.dumps(r,ensure_ascii=False,sort_keys=True,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ('prior_files','limits')},ensure_ascii=False))
