"""Metadata-only audit: never consumes raw text or model outputs, never grants admission."""
import collections as C, hashlib, itertools, json, pathlib as P, statistics as S, sys
def audit(root):
    paths={'contract':'a01/final-research-contract.json','history':'a01/historical-input-inventory.json','candidate':'a01/public-candidate-pool.json','source_host':'a01/source-host-result.json','fit_census':'n01/fit-census-partitioned-result.json'}
    raw={k:(root/p).read_bytes() for k,p in paths.items()}; data={k:json.loads(v) for k,v in raw.items()}
    rows=data['contract']['rows']; assert len(rows)==254
    buckets=C.defaultdict(list)
    for r in rows:
        assert not r['protected']
        buckets[r['role'],r['direction']].append(r)
        if r['role']=='fit':assert r['source_corpus']=='ALT' and r['train_allowed']
        else:assert not r['train_allowed']
    groups=C.defaultdict(set); hashes=C.defaultdict(set)
    for r in rows:
        groups[r['role']].add(r['group'])
        for h in ('source_normalized_sha256','reference_normalized_sha256','target_normalized_sha256'):
            v=r.get(h)
            if v:hashes[r['role']].add(v)
    overlap=[{'a':a,'b':b,'groups':len(groups[a]&groups[b]),'normalized_hashes_any_field':len(hashes[a]&hashes[b])} for a,b in itertools.combinations(sorted(groups),2)]
    counts={r+'/'+d:{'rows':len(v),'groups':len({x['group'] for x in v}),'corpora':dict(C.Counter(x['source_corpus'] for x in v)),'response_tokens':sum(x.get('response_tokens') or 0 for x in v),'response_length_median':S.median([x.get('response_tokens') or 0 for x in v])} for (r,d),v in sorted(buckets.items())}
    fit={d:{'groups':len(buckets['fit',d]),'target_kind':dict(C.Counter(x['target_kind'] for x in buckets['fit',d])),'response_tokens':counts['fit/'+d]['response_tokens'],'total_tokens':sum(x['tokens'] for x in buckets['fit',d])} for d in ('zh-my','my-zh')}
    ratio=fit['zh-my']['response_tokens']/fit['my-zh']['response_tokens']
    census=data['fit_census']; support={d:{k:{'positions':v['positions'],'other_group_hits':v['supported_by_other_fit_group'],'support_fraction':v['fraction'],'same_direction_hits':v['supported_by_other_same_direction_fit_group']} for k,v in z['response_position_support'].items()} for d,z in census['direction_stats'].items()}
    return {'status':'ACTUAL_METADATA_INVENTORY_PARTIAL_NO_NEW_ADMISSION','source_hashes':{paths[k]:hashlib.sha256(v).hexdigest() for k,v in raw.items()},'roles':counts,'cross_role_checks':overlap,'fit':fit,'response_token_ratio_zh_my_to_my_zh':ratio,'fit_only_ngram_support':support,'public_alt_official_train_articles_historical':data['source_host']['public_alt_overlap']['train_articles'],'public_omni_candidate_inventory':data['candidate']['counts'],'new_admitted_groups':0,'new_raw_rows_read':0,'new_model_requests':0,'new_updates':0,'final_panel_admitted':0,'limits':'Only previously bound metadata; exact group and normalized cross-field checks are descriptive, not full near/variant/semantic or private nonoverlap proof. Prior R1 roles remain frozen. No Omni fitting, no protected #13/native200 access, no previous held reuse. Unknown overlap/rights HOLD. Candidate source inventory is not legal clearance or new corpus admission.'}
if __name__=='__main__':P.Path(sys.argv[2]).write_text(json.dumps(audit(P.Path(sys.argv[1])),indent=2,ensure_ascii=False)+'\n')
