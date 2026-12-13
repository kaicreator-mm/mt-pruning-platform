"""Actual candidate-only structural analysis; no identity/rights/admission."""
import collections as C, hashlib, json, pathlib, zipfile, re, sys
P=pathlib.Path
PIN='fa0ee598f67d5158f5b779bfdedab22abf5887e9d94403c8b9cb28bb53e5b5a8'
PRIOR=('fa1cac1e1027a59b76990fb2da2ab37f380b57ee7a354f95d82a53a77531b36f','677875ef440a5124ca1b3f9c4cdd77275971cca5d5d318e0ddc27e9efe47c917','04c442f83ef77d236da1fb9285bcfad67d3d1fc4a84c284a3a662f4628b30022','20495552a3858784e6530a3e92139af78ddc79ba9fc5bb10afe8a6a1a9339936','3a8c1f4b3cbe20fcf9515c6a4f2b97af45ae8ad5136fa0c6739f118f8fb7d021','d7679573280513efb21a1b952bcf4d994c05cd46dfe75e8d0e65cbea2c8ff389')
MAP={'Bago (East)':('MMR007','MMR007'),'Bago (West)':('MMR008','MMR007'),'Shan (South)':('MMR014','MMR014'),'Shan (North)':('MMR015','MMR014'),'Shan (East)':('MMR016','MMR014')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fnv(s):
 h=2166136261;b=s.encode('utf-16-le')
 for i in range(0,len(b),2):h=((h^int.from_bytes(b[i:i+2],'little'))*16777619)&0xffffffff
 return f'{h:08x}'
def run(root,projection,out):
 p=root/'R38-R3-POI-clean-v3.zip';assert sha(p)==PIN
 with zipfile.ZipFile(p) as z:rows=[json.loads(l) for l in z.read('poi_clean_v3/priority950.reconciled.jsonl').splitlines()]
 ids={x['entity_id'] for x in rows};assert len(ids)==len(rows)==950
 seen=set();statuses=C.Counter()
 for i,h in enumerate(PRIOR,1):
  p=root/f'R38-R4-P01-secondary-crosswalk-v{i}.zip';assert sha(p)==h
  with zipfile.ZipFile(p) as z:
   n=[n for n in z.namelist() if n.endswith('crosswalk.jsonl')];assert len(n)==1
   batch=[json.loads(l) for l in z.read(n[0]).splitlines()]
  b={x['entity_id'] for x in batch};assert len(b)==len(batch) and b<=ids and not seen&b
  seen|=b;statuses.update(x['status'] for x in batch)
 assert len(seen)==495
 raw=projection.read_text();assert fnv(raw)=='9b9bdc07'
 source={};prefix=C.defaultdict(list)
 for line in raw.splitlines():
  parent,aggregate,ends=line.split('|');assert re.fullmatch(r'MMR\d{3}D\d{3}',parent)
  for end in ends.split(','):
   code=parent[:6]+end;assert re.fullmatch(r'MMR\d{9}',code) and code not in source
   v=dict(code=code,parent=parent,aggregate=aggregate);source[code]=v;prefix[code[:-3]].append(v)
 assert len(source)==137
 districts={}
 for r in rows:
  a=r['admin_hierarchy'];k=(a['state_region'],a['district'])
  if r['source_id']=='SRC-MIMU-PCODE-V97' and r['category']=='admin_district' and k[0] in MAP:
   assert k not in districts;districts[k]=r['source_record_id']
 remaining=[r for r in rows if r['entity_id'] not in seen]
 scope=[r for r in remaining if r['source_id']=='SRC-MIMU-PCODE-V97' and r['category'] in ('township','city_town')];assert len(scope)==144
 results=[];stats=C.Counter();regions=C.Counter();multi=0
 for r in scope:
  a=r['admin_hierarchy'];region=a['state_region'];split,aggregate=MAP[region];code=r['source_record_id'];assert code.startswith(split)
  d=districts.get((region,a['district']));candidates=prefix.get(code,[]) if r['category']=='township' else ([source[code]] if code in source else [])
  if len(candidates)>1:multi+=1
  same=[x for x in candidates if x['parent']==d and x['aggregate']==aggregate]
  status='NO_CODE_LINK' if not candidates else 'PARENT_OR_AGGREGATE_UNCONFIRMED' if not same else 'UNIQUE_STRUCTURAL_LINK' if len(same)==1 else 'MULTIPLE_STRUCTURAL_LINKS'
  stats[status]+=1;regions[region]+=1
  results.append(dict(entity_id=r['entity_id'],category=r['category'],candidate_code=code,parent=d,split=split,secondary_aggregate=aggregate,candidates=candidates,status=status,bilingual_names_checked=False,official_verified=False,training_eligible=False))
 other=[r for r in remaining if r['entity_id'] not in {x['entity_id'] for x in results}]
 report=dict(status='STRUCTURAL_PREFLIGHT_ONLY',prior_full_secondary_reviews=len(seen),prior_status_counts=dict(statuses),new_structural_preflight=len(results),full_secondary_reviews_unchanged=495,other_unreviewed=len(other),remaining_by_source_category={a+'|'+b:n for (a,b),n in sorted(C.Counter((r['source_id'],r['category']) for r in other).items())},split_region_counts=dict(regions),structural_counts=dict(stats),multiple_prefix_candidates=multi,source_rows=len(source),source_commit='1f962897a457070e8638bfbcc1217bd725bed8b1',source_blob='02a4eee45191c94550ddc845fdeb86bb658a493e',source_projection_sha256=sha(projection),source_projection_fnv=fnv(raw),official_verified=0,chinese_verified=0,training_admitted=0,limits='Code/parent/aggregate only; split-to-aggregate link does not establish entity equivalence; no bilingual name check in this preflight.')
 out.mkdir(exist_ok=True,parents=True)
 (out/'structural-candidates.jsonl').write_text(''.join(json.dumps(x,sort_keys=True,ensure_ascii=False)+'\n' for x in results));(out/'analysis-report.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n');print(json.dumps(report,sort_keys=True))
if __name__=='__main__':run(*map(P,sys.argv[1:]))
