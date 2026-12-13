"""Compare pinned secondary projection to V3 township/city candidates.
Code-prefix links and conflicting levels are hypotheses, never identity merges.
Source: Open Admin Data Myanmar Administrative Divisions (publisher CC-BY-4.0).
"""
import argparse, collections, hashlib, json, re, unicodedata, zipfile
from pathlib import Path

REGIONS={'Sagaing':'MMR005','Magway':'MMR009'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def en(s):return ' '.join(unicodedata.normalize('NFC',s).casefold().split())
def my(s):return unicodedata.normalize('NFC',s.strip())
def fnv(s):
 b=s.encode('utf-16-le');h=2166136261
 for i in range(0,len(b),2):h=((h^int.from_bytes(b[i:i+2],'little'))*16777619)&0xffffffff
 return f'{h:08x}'
def run(archive,extract,prior,prior2,out):
 assert sha(archive)=='fa0ee598f67d5158f5b779bfdedab22abf5887e9d94403c8b9cb28bb53e5b5a8'
 assert sha(extract)=='c5745374d5c2773348f2fdf6499cded326472820943b6c4abd968264ccf577a3'
 assert sha(prior)=='fa1cac1e1027a59b76990fb2da2ab37f380b57ee7a354f95d82a53a77531b36f'
 assert sha(prior2)=='677875ef440a5124ca1b3f9c4cdd77275971cca5d5d318e0ddc27e9efe47c917'
 raw=extract.read_text();assert fnv(raw)=='03ae2f1c' and len(raw.splitlines())==74
 secondary={};by_prefix=collections.defaultdict(list)
 for line in raw.splitlines():
  code,name_en,name_my,district,district_en,region=line.split('|')
  assert re.fullmatch(r'MMR\d{9}',code) and code not in secondary and region in REGIONS.values()
  r=dict(code=code,en=name_en,my=name_my,district_code=district,district_en=district_en,region_code=region,declared_level=3)
  secondary[code]=r;by_prefix[code[:-3]].append(r)
 with zipfile.ZipFile(archive) as z:rows=[json.loads(l) for l in z.read('poi_clean_v3/priority950.reconciled.jsonl').splitlines()]
 assert len(rows)==950 and len({r['entity_id'] for r in rows})==950
 with zipfile.ZipFile(prior) as z:
  names=[n for n in z.namelist() if n.endswith('/admin-crosswalk.jsonl') or n=='admin-crosswalk.jsonl'];assert len(names)==1
  old=[json.loads(l) for l in z.read(names[0]).splitlines()]
 assert len(old)==93
 with zipfile.ZipFile(prior2) as z:
  names=[n for n in z.namelist() if n.endswith('/town-crosswalk.jsonl') or n=='town-crosswalk.jsonl'];assert len(names)==1
  old2=[json.loads(l) for l in z.read(names[0]).splitlines()]
 assert len(old2)==106 and not ({r['entity_id'] for r in old}&{r['entity_id'] for r in old2})
 old+=old2
 assert len({r['entity_id'] for r in old})==199
 districts={}
 for r in rows:
  a=r['admin_hierarchy'];region=a['state_region']
  if r['source_id']=='SRC-MIMU-PCODE-V97' and r['category']=='admin_district' and region in REGIONS:
   k=(region,a['district']);assert k not in districts;districts[k]=r['source_record_id']
 scope=[r for r in rows if r['source_id']=='SRC-MIMU-PCODE-V97' and r['category'] in ('township','city_town') and r['admin_hierarchy']['state_region'] in REGIONS]
 assert len(scope)==90 and not ({r['entity_id'] for r in old}&{r['entity_id'] for r in scope})
 result=[];counts=collections.Counter();categories=collections.defaultdict(collections.Counter);multi=0
 for r in scope:
  a=r['admin_hierarchy'];kind=r['category'];code=r['source_record_id'];region=REGIONS[a['state_region']];district=districts.get((a['state_region'],a['district']))
  # Only remove the explicit terminal category label, not generic substrings.
  e=en(re.sub(r' (Township|Town|City)$','',r['names']['en']));m=my(r['names']['my']);m=my(m.removesuffix('မြို့နယ်')) if kind=='township' else m
  candidates=by_prefix.get(code,[]) if kind=='township' else ([secondary[code]] if code in secondary else [])
  comparisons=[]
  for s in candidates:
   comparisons.append(dict(secondary=s,exact_en_after_category_suffix=e==en(s['en']),exact_my_after_township_suffix=m==my(s['my']),exact_parent=district is not None and district==s['district_code'],exact_region=region==s['region_code'],exact_code=code==s['code']))
  full=[x for x in comparisons if all(x[k] for k in ('exact_en_after_category_suffix','exact_my_after_township_suffix','exact_parent','exact_region'))]
  if kind=='township':
   assert re.fullmatch(r'MMR\d{6}',code)
   if len(candidates)>1:multi+=1
   status='PREFIX_UNIQUE_CONTEXT_MATCH_LEVEL_UNCONFIRMED' if len(full)==1 else 'PREFIX_MULTIPLE_CONTEXT_MATCH_REVIEW' if len(full)>1 else 'PREFIX_FIELD_DIFFERENCE_REVIEW' if candidates else 'PREFIX_ABSENT_REVIEW'
  else:
   status='EXACT_CODE_CONTEXT_MATCH_DECLARED_LEVEL_CONFLICT' if len(full)==1 else 'EXACT_CODE_FIELD_DIFFERENCE_LEVEL_CONFLICT' if candidates else 'EXACT_CODE_ABSENT_REVIEW'
  counts[status]+=1;categories[kind][status]+=1
  result.append(dict(entity_id=r['entity_id'],group_id=r['group_id'],category=kind,candidate_code=code,candidate_names=r['names'],candidate_district_code=district,candidate_region_code=region,comparisons=comparisons,context_matches=len(full),status=status,identity_merge=False,official_mimu_row_verified=False,chinese_name_verified=False,training_eligible=False,independent_bilingual_verified=False,rights_review_unchanged=True))
 summary=dict(status='SECONDARY_CROSS_LEVEL_DIAGNOSTIC_NOT_ENTITY_QUALIFICATION',priority_total=950,previous_reviewed=199,new_reviewed=len(result),cumulative_reviewed=199+len(result),unreviewed=950-199-len(result),secondary_records=len(secondary),secondary_declared_level=3,secondary_code_length_distribution=dict(collections.Counter(str(len(x)) for x in secondary)),township_prefix_multiple_candidates=multi,counts=dict(counts),by_category={k:dict(v) for k,v in categories.items()},official_mimu_row_verified=0,chinese_name_verified=0,training_admitted=0,split_assigned=0,source_independence_established=False,input_archive_sha256=sha(archive),previous_crosswalk_sha256=sha(prior),previous_crosswalk_v2_sha256=sha(prior2),secondary_extract_sha256=sha(extract),limits='Secondary publisher describes level 3 as township, yet codes use a longer form and overlap city_town candidate codes. Exact code/prefix/name context is corroborative only. No entity equivalence, upstream rights, Chinese meaning or official row verification established.')
 out.mkdir(exist_ok=True,parents=True)
 (out/'town-crosswalk.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in result))
 (out/'report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
 print(json.dumps(summary,ensure_ascii=False,indent=2));return summary
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('extract',type=Path);p.add_argument('prior',type=Path);p.add_argument('prior2',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.archive,a.extract,a.prior,a.prior2,a.out)
