"""Compare P01 priority first/second-level candidates with pinned secondary data.
No change of identity, rights, Chinese name provenance, or training admission.
Input extract: Open Admin Data, CC-BY-4.0 (declared by publisher), projected
from all-region.json and all-district.json at the exact commit in source.json.
"""
import argparse, collections, hashlib, json, re, unicodedata, zipfile
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm_en(s):return ' '.join(unicodedata.normalize('NFC',s).casefold().split())
def norm_my(s):return unicodedata.normalize('NFC',s.strip())
def fnv(s):
 h=2166136261
 for i in range(0,len(s.encode('utf-16-le')),2):
  h=((h^int.from_bytes(s.encode('utf-16-le')[i:i+2],'little'))*16777619)&0xffffffff
 return f'{h:08x}'
def run(archive,extract,out):
 assert sha(archive)=='fa0ee598f67d5158f5b779bfdedab22abf5887e9d94403c8b9cb28bb53e5b5a8','V3 archive identity'
 raw=extract.read_text();assert fnv(raw)=='644f4afc' and len(raw.splitlines())==92,'secondary extract'
 sec={}
 for line in raw.splitlines():
  c,en,my,parent=line.split('|');assert c not in sec;sec[c]={'id':c,'en':en,'my':my,'parent':parent}
 with zipfile.ZipFile(archive) as z: rows=[json.loads(l) for l in z.read('poi_clean_v3/priority950.reconciled.jsonl').splitlines()]
 assert len(rows)==950 and len({r['entity_id'] for r in rows})==950
 scope=[r for r in rows if r['source_id']=='SRC-MIMU-PCODE-V97' and r['category'] in ('admin_state_region','admin_district')]
 assert len(scope)==93
 state={r['admin_hierarchy']['state_region']:r['source_record_id'] for r in scope if r['category']=='admin_state_region'}
 delta=[];counts=collections.Counter();by_category=collections.defaultdict(collections.Counter)
 for r in scope:
  code=r['source_record_id'];kind=r['category'];names=r['names'];s=sec.get(code)
  candidate_en=norm_en(re.sub(r' District$','',names['en']) if kind=='admin_district' else names['en'])
  candidate_my=norm_my(names['my']);parent=state[r['admin_hierarchy']['state_region']] if kind=='admin_district' else ''
  en_equal=my_equal=parent_equal=False
  if s:
   en_equal=candidate_en==norm_en(s['en']);my_equal=candidate_my==norm_my(s['my']);parent_equal=parent==s['parent']
   status='CODE_NAME_PARENT_MATCH_SECONDARY_ONLY' if en_equal and my_equal and parent_equal else 'SAME_CODE_FIELD_DIFFERENCE_REVIEW'
  else:status='CODE_ABSENT_SECONDARY_REVIEW'
  # No alias insertion, identity merge, or normalization of split/aggregate region names.
  alt=[v['id'] for v in sec.values() if (bool(v['parent'])==(kind=='admin_district')) and norm_en(v['en'])==candidate_en and norm_my(v['my'])==candidate_my]
  entry={'entity_id':r['entity_id'],'group_id':r['group_id'],'category':kind,'candidate_code':code,'candidate_names':names,'candidate_parent_code':parent,'secondary_record':s,'exact_en_after_district_suffix':en_equal,'exact_my_nfc':my_equal,'exact_parent_code':parent_equal,'same_bilingual_name_secondary_codes':alt,'status':status,'official_mimu_row_verified':False,'chinese_name_verified':False,'rights_review_unchanged':True,'training_eligible':False,'independent_bilingual_verified':False}
  delta.append(entry);counts[status]+=1;by_category[kind][status]+=1
 assert len(delta)==93 and len({r['entity_id'] for r in delta})==93
 summary={'status':'SECONDARY_ADMIN_CROSSWALK_COMPLETE_NOT_OFFICIAL_QUALIFICATION','priority_total':len(rows),'reviewed':len(delta),'unreviewed':len(rows)-len(delta),'secondary_records':len(sec),'counts':dict(counts),'by_category':{k:dict(v) for k,v in by_category.items()},'secondary_same_code':sum(r['secondary_record'] is not None for r in delta),'same_code_en_equal':sum(r['exact_en_after_district_suffix'] for r in delta),'same_code_my_equal':sum(r['exact_my_nfc'] for r in delta),'same_code_parent_equal':sum(r['exact_parent_code'] for r in delta),'same_code_bilingual_equal_parent_different':sum(r['exact_en_after_district_suffix'] and r['exact_my_nfc'] and not r['exact_parent_code'] for r in delta),'official_mimu_row_verified':0,'chinese_name_verified':0,'training_admitted':0,'split_assigned':0,'source_independence_established':False,'input_archive_sha256':sha(archive),'secondary_extract_sha256':sha(extract),'limits':'Secondary dataset publication CC-BY-4.0 declaration; underlying lineage and rights not established. Exact matching only; no official row evidence or Chinese semantic validation. Preserve split/aggregate and parent differences for review.'}
 out.mkdir(exist_ok=True,parents=True)
 (out/'admin-crosswalk.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in delta))
 (out/'report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
 print(json.dumps(summary,ensure_ascii=False,indent=2));return summary
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('extract',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.archive,a.extract,a.out)
