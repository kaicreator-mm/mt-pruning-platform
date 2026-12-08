"""Exact public candidate reconstruction for independent source review.
Default only hashes/counts. Explicit --show-batch reveals requested public
source/reference text to the independent reviewer, not a training export.
"""
import argparse,csv,hashlib,io,json
from pathlib import Path
from prepare_retention_supplement import PINS,REV,load,sha
from prepare_candidate_pool import text_sha,norm
def reconstruct(root,source_dir):
    a=root/'docs/research/r38-r1/a01'
    p=json.loads((a/'public-candidate-pool.json').read_text())
    s=json.loads((a/'retention-supplement-candidate.json').read_text())
    raw=(source_dir/'burmese-chinese.csv').read_bytes()
    assert sha(raw)==p['source']['csv_sha256']
    omni=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    refs=[]
    for r in p['candidates']:
        if r['phase']!='core':continue
        x=omni[r['row']-1];src,tgt=r['direction'].split('-')
        col={'my':'burmese','zh':'chinese'}
        source=x[col[src]].strip();reference=x[col[tgt]].strip()
        assert text_sha(source)==r['source_sha256'] and text_sha(reference)==r['reference_sha256']
        refs.append({'group':r['group'],'id':str(r['row']),'corpus':'OmniL2L','role':r['role'],'direction':r['direction'],'source':source,'reference':reference,'source_sha256':r['source_sha256'],'reference_sha256':r['reference_sha256'],'status':'CANDIDATE_ONLY'})
    base=source_dir/'tico'
    for name,expected in PINS.items():assert sha((base/name).read_bytes())==expected
    data={}
    for split in ('dev','test'):
        data[split]={l:{x['stringID']:x for x in load(base/split/f'{split}.en-{l}.tsv')} for l in ('my','zh')}
    for r in s['representative_candidates']:
        src,tgt=r['direction'].split('-')
        x=data[r['split']][src][r['source_id']]
        y=data[r['split']][tgt][r['source_id']]
        assert x['sourceString']==y['sourceString'] and x['license']==y['license']==r['original_license']
        source=x['targetString'].strip();reference=y['targetString'].strip()
        assert text_sha(source)==r['source_sha256'] and text_sha(reference)==r['reference_sha256']
        assert text_sha(x['sourceString'].strip())==r['pivot_sha256']
        refs.append({'group':r['group'],'id':r['source_id'],'corpus':'TICO19','role':r['proposed_role'],'direction':r['direction'],'source':source,'reference':reference,'pivot_english':x['sourceString'],'source_url':r['source_url'],'original_license':r['original_license'],'source_sha256':r['source_sha256'],'reference_sha256':r['reference_sha256'],'status':'CANDIDATE_ONLY'})
    assert len(refs)==174 and len({x['group'] for x in refs})==174
    return refs
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('source_dir',type=Path)
    ap.add_argument('--show-batch',type=int)
    ap.add_argument('--batch-size',type=int,default=12)
    a=ap.parse_args()
    root=Path(__file__).resolve().parents[3]
    rows=reconstruct(root,a.source_dir)
    if a.show_batch is None:
        out={'status':'ACTUAL_PUBLIC_REVIEW_IDENTITIES_RECONSTRUCTED_NOT_QUALIFIED','count':len(rows),'omni':sum(r['corpus']=='OmniL2L' for r in rows),'tico':sum(r['corpus']=='TICO19' for r in rows),'ordered_manifest_sha256':sha(json.dumps([{k:v for k,v in x.items() if k not in ('source','reference','pivot_english')} for x in rows],sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()),'source_reference_hashes_verified':len(rows),'admitted':0,'model_execution':'NOT_RUN'}
    else:
        if not 1<=a.batch_size<=24 or a.show_batch<0:ap.error('invalid bounded batch')
        out=rows[a.show_batch*a.batch_size:(a.show_batch+1)*a.batch_size]
    print(json.dumps(out,ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__':main()
