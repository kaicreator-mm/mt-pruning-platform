"""R37 N01 source-only ALT candidate inventory; NOT semantic admission.
Only licensed historical train-candidate sources; dev identity metadata for overlap.
No target/reference use, no training, no held eligibility label or retrieval model."""
import collections as C,hashlib,json,pathlib,sys,unicodedata
# Fixed, common full lexical surface candidates, not adjudicated senses.
# Ambiguous senses and Burmese substring boundaries require independent context review.
SEEDS={
 'united_nations':{'zh-my':['联合国'],'my-zh':['ကုလသမဂ္ဂ']},
 'government':{'zh-my':['政府'],'my-zh':['အစိုးရ']},
 'police':{'zh-my':['警察','警方'],'my-zh':['ရဲတပ်ဖွဲ့','ရဲများ']},
 'president':{'zh-my':['总统'],'my-zh':['သမ္မတ']},
 'election':{'zh-my':['选举'],'my-zh':['ရွေးကောက်ပွဲ']},
 'hospital':{'zh-my':['医院'],'my-zh':['ဆေးရုံ']},
 'school_or_monastery':{'zh-my':['学校'],'my-zh':['ကျောင်း']},
 'bank':{'zh-my':['银行'],'my-zh':['ဘဏ်']},
 'reporter':{'zh-my':['记者'],'my-zh':['သတင်းထောက်']},
 'committee':{'zh-my':['委员会'],'my-zh':['ကော်မတီ']},
 'university':{'zh-my':['大学'],'my-zh':['တက္ကသိုလ်']},
 'minister':{'zh-my':['部长'],'my-zh':['ဝန်ကြီး']},
}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(x):return unicodedata.normalize('NFC',x).casefold()
def hits(source,d):
 s=norm(source)
 return sorted(k for k,v in SEEDS.items() if any(norm(x) in s for x in v[d]))
def summarize(rows):
 bydir={d:[] for d in ('zh-my','my-zh')}; pairs=C.defaultdict(dict)
 for a in rows:
  d=a['direction'];oid=a['original_id'];h=hits(a['source'],d)
  assert d not in pairs[oid];pairs[oid][d]=h
  bydir[d].append((a['article'],oid,h))
 groups={}
 for d,v in bydir.items():
  k=C.Counter(t for _,_,h in v for t in h)
  groups[d]={'rows':len(v),'source_groups':len({o for _,o,_ in v}),'articles':len({a for a,_,_ in v}),'any_surface_hit':sum(bool(h) for _,_,h in v),'multi_candidate_hit':sum(len(h)>1 for _,_,h in v),'per_seed':dict(sorted(k.items())),'per_seed_distinct_articles':{t:len({a for a,_,h in v if t in h}) for t in SEEDS}}
 linked=[v for v in pairs.values() if set(v)=={'zh-my','my-zh'}]
 cross=C.Counter(t for v in linked for t in set(v['zh-my'])&set(v['my-zh']))
 return {'directions':groups,'original_groups':len(pairs),'reverse_linked_original_groups':len(linked),'linked_source_surface_same_seed':dict(sorted(cross.items())),'linked_groups_with_any_shared_seed':sum(bool(set(v['zh-my'])&set(v['my-zh'])) for v in linked)}
def main(root,out):
 r=pathlib.Path(root);p=r/'candidate-manifest.json';assert sha(p)=='f65352b81d5cf945284a7e0cca36b0151a85f4c193be2b4498ea06ba2b354676';m=json.loads(p.read_bytes())
 for n,v in m['files'].items():assert (r/n).stat().st_size==v['bytes'] and sha(r/n)==v['sha256']
 # Read only source fields for candidate lexical coverage. No reference or target consumed.
 a=[json.loads(l) for l in (r/'train-candidates.jsonl').open()]
 b=[{k:z[k] for k in ('id','original_id','article','direction','official_split','semantic_status')} for l in (r/'dev-candidates.jsonl').open() for z in [json.loads(l)]]
 assert len(a)==2400 and len(b)==500 and len({z['id'] for z in a})==len(a)
 assert all(z['license']=='CC-BY-4.0' and z['official_split']=='train' for z in a)
 assert not {z['original_id'] for z in a}&{z['original_id'] for z in b}
 assert not {z['article'] for z in a}&{z['article'] for z in b}
 res={'status':'ACTUAL_LICENSED_SOURCE_CANDIDATE_INVENTORY_NOT_N01_ELIGIBILITY','manifest_sha256':sha(p),'train_sha256':sha(r/'train-candidates.jsonl'),'dev_metadata_file_sha256':sha(r/'dev-candidates.jsonl'),'license':m['license'],'semantic_status_counts':dict(C.Counter(z['semantic_status'] for z in a)),'dev_metadata_only_count':len(b),'train_dev_original_id_overlap':0,'train_dev_article_overlap':0,'seed_lexical_candidates':SEEDS,'source_surface_stats':summarize(a),'limitations':['Raw source surface presence is not full semantic unit validation, word boundary, disambiguation, correct candidate or held utility.','Fixed seeds are builder-selected common news terms, not independent bilingual labels; reverse linked source cooccurrence is descriptive only.','ALT train candidates remain semantic HOLD. No exhaustive history exposure or #13 custodian overlap proof; no fresh eligibility panel frozen, no train admission, no target/reference retrieval, no memory model.','News only; not representative of all translation tasks.']}
 pathlib.Path(out).write_text(json.dumps(res,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
 print('N01_ACTUAL',json.dumps({'semantic_status_counts':res['semantic_status_counts'],'stats':res['source_surface_stats']},ensure_ascii=False))
if __name__=='__main__':main(*sys.argv[1:])
