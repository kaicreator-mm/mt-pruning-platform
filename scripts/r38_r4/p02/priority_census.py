"""Read-only priority census and actual candidate-only P02 dry run."""
import hashlib,json,zipfile,sys
from pathlib import Path
from collections import Counter,defaultdict
from release_builder import prepare_release
from poi_lookup import norm, LANGS
HASHES={
'v3.zip':'fa0ee598f67d5158f5b779bfdedab22abf5887e9d94403c8b9cb28bb53e5b5a8',
'prep.zip':'fbd16ff9ec70dad8757dfb5df6cdc6412cf20a32bef34b3e127ab746f3b58d45',
'1.zip':'fa1cac1e1027a59b76990fb2da2ab37f380b57ee7a354f95d82a53a77531b36f',
'2.zip':'677875ef440a5124ca1b3f9c4cdd77275971cca5d5d318e0ddc27e9efe47c917',
'3.zip':'04c442f83ef77d236da1fb9285bcfad67d3d1fc4a84c284a3a662f4628b30022',
'4.zip':'20495552a3858784e6530a3e92139af78ddc79ba9fc5bb10afe8a6a1a9339936',
'5.zip':'3a8c1f4b3cbe20fcf9515c6a4f2b97af45ae8ad5136fa0c6739f118f8fb7d021',
'6.zip':'d7679573280513efb21a1b952bcf4d994c05cd46dfe75e8d0e65cbea2c8ff389'}
def read(path,suffix):
    with zipfile.ZipFile(path) as z:
        names=[n for n in z.namelist() if n.endswith(suffix)]
        if len(names)!=1:raise ValueError(('archive member',suffix,names))
        return [json.loads(l) for l in z.read(names[0]).splitlines()]
def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
def main(w,out):
    for name,h in HASHES.items():
        assert hashlib.sha256((w/name).read_bytes()).hexdigest()==h,name
    rows=read(w/'v3.zip','priority950.reconciled.jsonl')
    ids={r['entity_id']:r for r in rows}
    assert len(rows)==len(ids)==950 and all(r['training_eligible'] is False and r['independent_bilingual_verified'] is False for r in rows)
    groups=read(w/'v3.zip','split_groups.unassigned.jsonl')
    entity_groups={}
    for g in groups:
        for e in g['entity_ids']:
            assert e not in entity_groups
            entity_groups[e]=g['group_id']
    assert all(entity_groups[e]==r['group_id'] for e,r in ids.items())
    reviewed={}
    for i,count in enumerate((93,106,90,37,70,99),1):
        a=read(w/f'{i}.zip','crosswalk.jsonl');assert len(a)==count
        for r in a:
            e=r['entity_id'];assert e in ids and e not in reviewed and r['training_eligible'] is False
            reviewed[e]=r['status']
    structural={}
    for r in read(w/'prep.zip','structural-candidates.jsonl'):
        e=r['entity_id'];assert e in ids and e not in reviewed and e not in structural
        assert r['training_eligible'] is False and r['bilingual_names_checked'] is False
        structural[e]=r['status']
    rest=set(ids)-set(reviewed)-set(structural)
    assert (len(reviewed),len(structural),len(rest))==(495,144,311)
    def counts(rs,key):
        return dict(sorted(Counter(str(r[key]) for r in rs).items()))
    def bucket(e):
        return 'SECONDARY_REVIEWED' if e in reviewed else 'STRUCTURAL_ONLY' if e in structural else 'REMAINING_SOURCE_REVIEW'
    aliases=defaultdict(lambda:defaultdict(set)); surfaces=defaultdict(set)
    bad=Counter(); alias_count=0; candidate_alias_rows=0
    for r in rows:
        for lang,text in r['names'].items():
            if lang not in LANGS or not isinstance(text,str) or not text.strip():
                bad['missing_or_invalid_canonical']+=1;continue
            key=norm(text,lang);surfaces[lang,key].add(r['entity_id'])
    for r in read(w/'v3.zip','aliases.reconciled_candidates.jsonl'):
        e=r['entity_id']
        if e not in ids:continue
        candidate_alias_rows+=1
        assert r['training_eligible'] is False
        lang,text=r['lang'],r['text']
        if lang not in LANGS or not isinstance(text,str) or not text.strip():
            bad['missing_or_invalid_alias']+=1;continue
        aliases[e][lang].add(text);surfaces[lang,norm(text,lang)].add(e);alias_count+=1
    candidates=[]
    for e,r in sorted(ids.items()):
        names={lang:t for lang,t in r['names'].items() if lang in LANGS and isinstance(t,str) and t.strip()}
        candidates.append({'entity_id':e,'names':names,'aliases':{k:sorted(v) for k,v in aliases[e].items()}})
    lookup,ledger=prepare_release(candidates,{}, {}, {},role='fit')
    assert ledger['indexed_count']==0 and not ledger['groups'] and not ledger['entities']
    assert ledger['quarantine_alias_count']==len(surfaces)
    # Exercise each distinct actual normalized candidate alias; never emit its text.
    results=Counter()
    for lang,key in sorted(surfaces):
        target=next(l for l in sorted(LANGS) if l!=lang)
        d=lookup.query(key,lang,target,'fit')
        assert d.status=='ABSTAIN' and d.reason=='UNRESOLVED_ALIAS' and d.target_name is None
        results[d.reason]+=1
    assert lookup.query('__fictional_unseen_probe__','en','zh','fit').status=='ABSTAIN'
    summary={'priority_total':len(ids),'secondary_reviewed':len(reviewed),'structural_only':len(structural),'remaining':len(rest),
      'remaining_by_category':counts([ids[e] for e in rest],'category'),
      'remaining_by_source':counts([ids[e] for e in rest],'source_id'),
      'remaining_by_rights':counts([ids[e] for e in rest],'rights'),
      'remaining_context_required':sum(bool(ids[e]['context_required']) for e in rest),
      'remaining_unique_groups':len({ids[e]['group_id'] for e in rest}),
      'priority_groups':len({r['group_id'] for r in rows}),
      'candidate_alias_rows':candidate_alias_rows,'valid_candidate_alias_rows':alias_count,
      'quarantine_unique_surfaces':len(surfaces),'ambiguous_surfaces':sum(len(v)>1 for v in surfaces.values()),
      'quarantine_queries':dict(results),'invalid_or_empty_fields':dict(bad),
      'actual_indexed':0,'role_assigned':0,'training_admitted':0,'full_secondary_new':0,
      'scope':'V3 priority canonical names and V3 reconciled candidate aliases only; not full original flat alias inventory'}
    out.mkdir(parents=True,exist_ok=True);dump(out/'aggregate-report.json',summary)
    with (out/'private-review-worklist.jsonl').open('w') as f:
        for e,r in sorted(ids.items()):
            obj={'entity_id':e,'group_id':r['group_id'],'category':r['category'],'source_id':r['source_id'],'source_record_id':r['source_record_id'],'bucket':bucket(e),'prior_status':reviewed.get(e,structural.get(e)), 'context_required':r['context_required'],'training_eligible':False}
            f.write(json.dumps(obj,sort_keys=True,ensure_ascii=False)+'\n')
    print(json.dumps(summary,sort_keys=True,ensure_ascii=False))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
