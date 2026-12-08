"""CPU-side overlap against exact registered Wave01 source-only panels."""
import collections,csv,hashlib,io,json,sys
from pathlib import Path
from prepare_candidate_pool import historical,text_sha
from reconstruct_review_candidates import reconstruct
from verify_public_source_host import overlap
def run(root,source_dir):
    f=source_dir/'wave01-source-only.json'; raw=f.read_bytes();h=json.loads(raw)
    assert h['status']=='SOURCE_ONLY_HISTORY_PROJECTION_NOT_CLEARANCE'
    assert len(h['files'])==10 and len(h['rows'])==4000
    counts=collections.Counter(r['direction'] for r in h['rows'])
    assert counts=={'my-zh':2000,'zh-my':2000}
    assert all(r['split']=='source_panel' and set(r)=={'id','group','direction','split','source'} for r in h['rows'])
    p=json.loads((root/'docs/research/r38-r1/a01/public-candidate-pool.json').read_text())
    csvraw=(source_dir/'burmese-chinese.csv').read_bytes()
    assert hashlib.sha256(csvraw).hexdigest()==p['source']['csv_sha256']
    pairs=list(csv.DictReader(io.StringIO(csvraw.decode('utf-8-sig'))))
    members={row:g['group'] for g in p['groups'] for row in g['rows']}
    tico=[r for r in reconstruct(root,source_dir) if r['corpus']=='TICO19']
    known,_=historical(root,source_dir)
    exact_tico=[r['group'] for r in tico if r['source_sha256'] in known or r['reference_sha256'] in known]
    stats={};collisions={}
    for lang,col in [('my','burmese'),('zh','chinese')]:
        items=[(members[i],pairs[i-1][col].strip()) for i in sorted(members)]
        items.extend((r['group'],r['source'] if r['direction'].split('-')[0]==lang else r['reference']) for r in tico)
        hist=[('WAVE01:'+r['id'],r['source']) for r in h['rows'] if r['direction'].split('-')[0]==lang]
        result,compared=overlap(items,hist)
        stats[lang]={'omni_rows':len(members),'tico_representatives':len(tico),'wave01_sources':len(hist),'jaccard_pairs_compared':compared,'collision_groups':len(result)}
        collisions[lang]=result
    excluded=set(exact_tico)|{r['public_group'] for rs in collisions.values() for r in rs}
    return {'status':'ACTUAL_BOUNDED_WAVE01_SOURCE_ONLY_OVERLAP_NOT_ADMISSION','files':h['files'],'projection_sha256':hashlib.sha256(raw).hexdigest(),'projection_wall_seconds':h['read_only_source_projection_wall_seconds'],'stats':stats,'collisions':collisions,'tico_known_r37_raw_hash_collisions':exact_tico,'collision_group_count':len(excluded),'excluded_groups':sorted(excluded),'limits':'Wave01 4000 archived nonprotected source strings only, both directions; no target/reference fields used; same-language candidate source AND reference compared; exact normalized or trigram Jaccard >=.80. TICO also checked against known R37 raw hashes, not full ALT near-overlap, all historical corpora, semantic duplicates, pretraining, or private custody. No new data admission, no model execution.'}
if __name__=='__main__':print(json.dumps(run(Path(__file__).resolve().parents[3],Path(sys.argv[1])),ensure_ascii=False,sort_keys=True,indent=2))
