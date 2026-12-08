"""Bind exact independent quota receipts and prior actual request witnesses.
No authority to admit or dispatch is inferred from complete quotas.
"""
import collections,csv,hashlib,io,json,re,sys
from pathlib import Path
from prepare_quota_replacements import build as replay_prior, QUOTA,DIRECTIONS
from prepare_candidate_pool import text_sha,norm
from reconstruct_review_candidates import reconstruct
from reconstruct_quota_queue import reconstruct as reconstruct_queue
RECEIPTS=(7522398083,7522399209,7522423394)
def sha(b):return hashlib.sha256(b).hexdigest()
def readj(p):return json.loads(p.read_text())
def table(s):
    t=re.findall(r'```tsv\n(.*?)\n```',s,re.S);assert len(t)==1
    return list(csv.DictReader(io.StringIO(t[0]),delimiter='\t'))
def unique(rows,key):
    result={r[key]:r for r in rows}
    assert len(result)==len(rows),key
    return result
def build(root,src):
    d=root/'docs/research/r38-r1/a01'
    old=readj(d/'quota-replacement-candidate.json')
    assert replay_prior(root,src)==old
    q=reconstruct_queue(root,src)
    texts={i:(src/f'review-{i}.md').read_bytes() for i in RECEIPTS}
    for b in texts.values():
        assert b'e0eaf974a7ba4ee086193b72e71857d09fc0380e' in b and b'f5111dbce2edb7e781f8e8806d2cf1705389c6ef' in b
    assert b'FINAL_PROPOSED_ROLE_ROWS=144/144' in texts[RECEIPTS[2]] and b'NEW_DATA_ADMITTED=0' in texts[RECEIPTS[2]]
    new=table(texts[RECEIPTS[0]].decode());assert len(new)==83
    by={(int(r['queue']),int(r['queue_position'])):r for r in new}
    assert len(by)==83
    new_selected=[];exposures=[]
    for qi,queue in enumerate(q):
        accepted=0;unread=False
        for cand in queue['candidates']:
            pos=cand['queue_position'];r=by[qi,pos]
            for k in ('group','direction','source_sha256','reference_sha256'):assert r[k]==cand[k]
            assert r['id']==cand['source_id'] and r['original_role']==queue['role']
            disp=r['disposition'];chosen=r['proposed_final_role']!='NONE'
            assert disp in ('ACCEPT_RESEARCH_REFERENCE','HOLD','REJECT','NOT_REVIEWED_QUEUE_REMAINDER')
            assert chosen==(disp=='ACCEPT_RESEARCH_REFERENCE')
            if disp=='NOT_REVIEWED_QUEUE_REMAINDER':
                assert accepted==queue['vacancies'];unread=True
            else:assert not unread and accepted<queue['vacancies']
            if chosen:
                assert r['proposed_final_role']==queue['role'];accepted+=1
                new_selected.append(dict(r,review_receipt=f'#69/{RECEIPTS[0]}'))
            exposures.append(dict(r,review_receipt=f'#69/{RECEIPTS[0]}'))
        assert accepted==queue['vacancies']
    assert collections.Counter(x['disposition'] for x in exposures)=={'ACCEPT_RESEARCH_REFERENCE':37,'HOLD':10,'REJECT':2,'NOT_REVIEWED_QUEUE_REMAINDER':34}
    expected=unique(old['inherited_proposed_rows']+new_selected,'group')
    assert len(expected)==144
    final=table(texts[RECEIPTS[1]].decode());assert len(final)==144 and len(unique(final,'group'))==144
    assert set(expected)=={r['group'] for r in final}
    raw=unique(reconstruct(root,src)+[r for k in q for r in k['candidates']],'group')
    p=readj(d/'public-candidate-pool.json');tico=unique(readj(d/'retention-supplement-candidate.json')['representative_candidates'],'group')
    t1=readj(d/'candidate-tokenization.json');t2=readj(d/'quota-source-host-result.json')
    assert t1['request_spec_sha256']==t2['tokenization']['request_spec_sha256']
    assert not t1['context_limit_holds'] and not t2['tokenization']['context_limit_holds']
    assert t2['tico_alt_overlap']['collision_group_count']==0
    tok=unique(t1['rows']+t2['tokenization']['rows'],'group')
    result=[];seen=set();seen_text={};coverage=collections.defaultdict(collections.Counter)
    for row in final:
        e=expected[row['group']];g=row['group']
        for k in ('group','id','direction','source_sha256','reference_sha256','review_receipt','tags'):assert row[k]==e[k],(g,k)
        assert row['role']==e['proposed_final_role']
        r=raw[g];t=tok[g]
        for k in ('source_sha256','reference_sha256','direction'):assert row[k]==r[k]==t[k]
        assert text_sha(r['source'])==row['source_sha256'] and text_sha(r['reference'])==row['reference_sha256']
        normsrc,normref=text_sha(norm(r['source'])),text_sha(norm(r['reference']))
        for h in (row['source_sha256'],row['reference_sha256'],normsrc,normref):
            assert seen_text.setdefault(h,g)==g,('cross-group exact/reverse/normalized',g)
        assert g not in seen;seen.add(g)
        for tag in row['tags'].split(';'):coverage[row['direction'],row['role']][tag]+=1
        is_tico=g in tico
        provenance=({'corpus':'TICO19','revision':readj(d/'retention-supplement-candidate.json')['source']['revision'],'original_license':tico[g]['original_license'],'source_url':tico[g]['source_url'],'pivot_sha256':tico[g]['pivot_sha256'],'translation_license_declared':'CC0'} if is_tico else {'corpus':'OmniL2L','revision':p['source']['revision'],'license_declared':'CC BY 4.0','attribution':p['source']['attribution'],'row':int(row['id']),'source_lineage':'NOT_VERIFIED_PER_ROW'})
        result.append(dict(row,phase='core',source_id=('TICO19:' if is_tico else 'OMNIL2L:')+row['id'],source_normalized_sha256=normsrc,reference_normalized_sha256=normref,provenance=provenance,prompt_text_sha256=t['prompt_text_sha256'],prompt_token_sha256=t['prompt_token_sha256'],prompt_tokens=t['prompt_tokens'],request_sha256=t['request_sha256'],train_allowed=False,status='REFERENCE_REVIEWED_PENDING_AUTHORITY_NOT_ADMITTED'))
    counts=collections.Counter((r['direction'],r['role']) for r in result)
    assert counts=={(d,r):n for d in DIRECTIONS for r,n in QUOTA.items()}
    assert len({r['source_id'] for r in result})==144 and len({r['request_sha256'] for r in result})==144
    assert collections.Counter(r['provenance']['corpus'] for r in result)=={'OmniL2L':134,'TICO19':10}
    f=readj(root/'docs/research/r37/d02/conditional-fit-binding.json')['conditional_selected']
    fit_hash={r[k] for r in f for k in ('source_sha256','target_sha256','human_reference_sha256')}
    assert not fit_hash&set(seen_text)
    return {'status':'ACTUAL_144_REFERENCE_AND_REQUEST_BINDING_PENDING_ADMISSION','review_receipt_hashes':{str(k):sha(v) for k,v in texts.items()},'prior_review_refs':old['review_refs'],'final_review_refs':[f'#69/{i}' for i in RECEIPTS],'role_counts':[{'direction':k[0],'role':k[1],'count':v} for k,v in sorted(counts.items())],'selected':result,'replacement_exposure_ledger':exposures,'inherited_exposure_ledger_ref':'quota-replacement-candidate.json','counts':{'final_selected':144,'inherited':107,'new':37,'fit_historical':110,'replacement_text_reviewed':49,'replacement_unread':34,'new_admitted':0},'coverage_tags':[{'direction':k[0],'role':k[1],'tags':dict(sorted(v.items()))} for k,v in sorted(coverage.items())],'exact_selected_group_text_collisions':0,'known_fit_raw_hash_collisions':0,'request_spec_sha256':t1['request_spec_sha256'],'limits':['Actual reference quality scope from independent LLM review, no human gold. No new numeric per-role requirement; broad coverage only, limitations in #69/7522423394.','No selected raw/normalized hash collisions across new eval or known fit raw hashes; prior bounded ALT/Wave01 and within-source near checks inherited; final fit normalized reconstruction pending source-host lease. No claim of all-history/private/pretraining clearance.','Source rights policy acceptance or verification and custody receipt or Owner-authorized scoped R38 ADS amendment still required. No actual admission or dispatch.','No raw text committed.']}
if __name__=='__main__':print(json.dumps(build(Path(__file__).resolve().parents[3],Path(sys.argv[1])),ensure_ascii=False,sort_keys=True,indent=2))
