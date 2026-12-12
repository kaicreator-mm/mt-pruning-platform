#!/usr/bin/env python3
"""V2: priority first, then whole-corpus normalization and linkage. No automatic admission."""
import argparse, collections as C, hashlib, json, re, unicodedata as U
from pathlib import Path

def sha(b):return hashlib.sha256(b).hexdigest()
def load(p):
    with p.open(encoding='utf8') as f:
        for line in f:
            if line.strip():yield json.loads(line)
def norm(s):return ' '.join(U.normalize('NFC',s).replace('\u200b','').replace('\ufeff','').split())
def key(s):return norm(s).casefold()
def dump(p,rs):
    with p.open('x',encoding='utf8') as f:
        for r in rs:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
def write(p,r):p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def main():
    a=argparse.ArgumentParser();a.add_argument('--v1',type=Path,required=True);a.add_argument('--out',type=Path,required=True);z=a.parse_args();src=z.v1;out=z.out;out.mkdir(exist_ok=False)
    # Trust only exact inherited files, not the source's self-check.
    for line in (src/'SHA256SUMS').read_text().splitlines():
        h,n=line.split(maxsplit=1);assert sha((src/n.lstrip('*')).read_bytes())==h,n
    E={e['entity_id']:e for p in sorted(src.glob('entities.*.jsonl')) for e in load(p)};assert len(E)==30000
    P={i for i,e in E.items() if e['cleaning_v1']['bucket']=='priority_review'};assert len(P)==950
    A=C.defaultdict(list);all_alias=[]
    for p in sorted(src.glob('aliases.*.jsonl')):
        for a in load(p):A[a['entity_id']].append(a);all_alias.append(a)
    assert len(all_alias)==134219
    groups={i:g['group_id'] for g in load(src/'split_groups.unassigned.jsonl') for i in g['entity_ids']};assert set(groups)==set(E)
    # Secondary provenance claims need distinct source identity; QIDs in notes are claims, not proof.
    qids=C.defaultdict(set); claimed={}
    for i,e in E.items():
        qs=set(re.findall(r'\bQ[1-9]\d*\b',' '.join([e['source_record_id'],e.get('notes',''),e.get('source_url','')])));claimed[i]=sorted(qs)
        for q in qs:qids[q].add(i)
    collisions={q:sorted(ids) for q,ids in qids.items() if len(ids)>1}
    # Source-backed sample: Yangon Q37995 links Chinese 仰光 and Myanmar ရန်ကုန်မြို့; city vs town label requires correction.
    # Hpapun Q19716569 English entity title corroborates identity only, not MIMU P-code or bilingual label.
    sample={'E4-MM-1225':{'url':'https://www.wikidata.org/wiki/Q37995','observation':'Q37995 Yangon, city; Chinese sitelink 仰光; Burmese sitelink ရန်ကုန်မြို့','proposed_zh':'仰光市','status':'CHINESE_CITY_TYPE_CORRECTION_CANDIDATE'},'E4-MM-0503':{'url':'https://www.wikidata.org/wiki/Q19716569','observation':'English title Hpapun District corroborates named identity only','status':'ENGLISH_IDENTITY_CORROBORATED_ONLY'}}
    ambiguous={(r['lang'],r['normalized_surface']):r['entity_ids'] for r in load(src/'ambiguity_index.hold.jsonl')}
    # Rebuild ambiguity on cleaned surface keys, including canonical and missing-flat aliases, without combining distinct source identities.
    idx=C.defaultdict(set)
    for i,e in E.items():
        for l in ('my','en','zh'):idx[(l,key(e[l+'_name']))].add(i)
    for a in all_alias:idx[(a['lang'],key(a['alias_text']))].add(a['entity_id'])
    missing=list(load(src/'alias_reconciliation.hold.jsonl'))
    for a in missing:idx[(a['lang_inferred'],key(a['alias_text']))].add(a['entity_id'])
    # V2 may connect V1 groups through zero-width cleanup; use union-find on inherited groups + new surfaces.
    par={i:i for i in E}
    def find(i):
        while par[i]!=i:par[i]=par[par[i]];i=par[i]
        return i
    def union(ids):
        ids=sorted(ids)
        for i in ids[1:]:par[find(i)]=find(ids[0])
    old=C.defaultdict(list)
    for i,g in groups.items():old[g].append(i)
    for ids in old.values():union(ids)
    for ids in idx.values():union(ids)
    merged=C.defaultdict(list)
    for i in sorted(E):merged[find(i)].append(i)
    g2={i:'POI-V2-'+sha('|'.join(ids).encode())[:16] for ids in merged.values() for i in ids}
    # Candidate source issue and evidence policy, deliberately separated from name normalization.
    def status(i,e):
        sid=e['source_id'];v=e['cleaning_v1'];flags=[]
        names={l:norm(e[l+'_name']) for l in ('my','en','zh')}
        if any(names[l]!=e[l+'_name'] for l in names):flags.append('ZERO_WIDTH_OR_WHITESPACE_NORMALIZED')
        if sid=='SRC-MIMU-PCODE-V97':
            rights='NONCOMMERCIAL_ATTRIBUTION_TERMS_CHECKED_GEODATA_PERMISSION_REVIEW'
            external='V97_RELEASE_CONFIRMED_ROW_NOT_RETRIEVED'
            code=e['source_record_id'];state=e['admin_hierarchy'].get('state_region','')
            if re.fullmatch(r'\d+',code):flags.append('NUMERIC_SOURCE_ID_NEEDS_PCODE_MAPPING')
            elif not re.fullmatch(r'MMR\d+(?:D\d+)?',code):flags.append('PCODE_FORMAT_REVIEW')
            if not state:flags.append('ADMIN_STATE_MISSING')
        elif sid=='SRC-WIKIDATA':
            rights='CC0_STRUCTURED_DATA_SOURCE_DECLARATION_ROW_NOT_VERIFIED';external='QID_ROW_NOT_RETRIEVED'
            if not re.fullmatch(r'Q[1-9]\d*',e['source_record_id']):flags.append('QID_FORMAT_REVIEW')
            if e['source_record_id'] not in e['source_url']:flags.append('QID_URL_MISMATCH')
        else:rights='REFERENCE_ONLY_GOOGLE_MAPS';external='REFERENCE_ONLY'
        if any(q in collisions for q in claimed[i]):flags.append('QID_SHARED_BY_MULTIPLE_ENTITY_IDS_REVIEW')
        if e['zh_verified'] and not claimed[i] and sid!='SRC-GOOGLE-MAPS':flags.append('CHINESE_PROVENANCE_NO_EXPLICIT_QID')
        canonical={l: [a['alias_id'] for a in A[i] if a['lang']==l and key(a['alias_text'])==key(names[l]) and a['verified'] and a['self_check']=='PASS'] for l in names}
        if not canonical['my'] or not canonical['en']:flags.append('MY_EN_CANONICAL_ALIAS_EVIDENCE_MISSING')
        if not canonical['zh']:flags.append('ZH_CANONICAL_ALIAS_EVIDENCE_MISSING')
        # Ambiguous surface keys need context, even when translation is plausible.
        amb={l:len(idx[(l,key(n))]) for l,n in names.items()}
        if max(amb.values())>1:flags.append('CONTEXT_REQUIRED_FOR_ENTITY_BINDING')
        if i in sample and 'proposed_zh' in sample[i]:flags.append('EXTERNAL_CITY_TYPE_NAME_CORRECTION_CANDIDATE')
        if i in sample and 'proposed_zh' not in sample[i]:external='SECONDARY_ENGLISH_TITLE_CORROBORATED_ROW_NOT_RETRIEVED'
        if i in sample and 'proposed_zh' in sample[i]:external='SECONDARY_CITY_IDENTITY_CORROBORATED_ROW_NOT_RETRIEVED'
        if sid=='SRC-GOOGLE-MAPS':bucket='reference_only'
        elif i in P:
            serious={'PCODE_FORMAT_REVIEW','QID_FORMAT_REVIEW','QID_URL_MISMATCH','MY_EN_CANONICAL_ALIAS_EVIDENCE_MISSING','ZH_CANONICAL_ALIAS_EVIDENCE_MISSING','QID_SHARED_BY_MULTIPLE_ENTITY_IDS_REVIEW','EXTERNAL_CITY_TYPE_NAME_CORRECTION_CANDIDATE','ADMIN_STATE_MISSING','NUMERIC_SOURCE_ID_NEEDS_PCODE_MAPPING'}
            bucket='priority_issue_review' if serious.intersection(flags) else 'priority_dictionary_candidate'
        else:bucket='hold'
        return dict(entity_id=i,source_id=sid,source_record_id=e['source_record_id'],source_url=e['source_url'],category=e['category'],names=names,admin_hierarchy=e['admin_hierarchy'],group_id=g2[i],prior_bucket=v['bucket'],bucket=bucket,flags=sorted(flags),source_status=external,rights_status=rights,claimed_qids=claimed[i],canonical_alias_evidence_ids=canonical,canonical_surface_entity_counts=amb,secondary_evidence=sample.get(i),original_provenance=v['provenance'],training_eligible=False,independent_bilingual_verified=False)
    # First process and persist the exact 950 priority rows, then continue across remainder.
    priority=[status(i,E[i]) for i in sorted(P)];dump(out/'priority950.review.jsonl',priority)
    assert {r['entity_id'] for r in priority}==P
    pc=[r for r in priority if r['bucket']=='priority_dictionary_candidate'];dump(out/'priority.dictionary_candidates.jsonl',pc)
    dump(out/'priority.issue_review.jsonl',[r for r in priority if r['bucket']=='priority_issue_review'])
    rest=[status(i,E[i]) for i in sorted(set(E)-P)];dump(out/'remaining29050.review.jsonl',rest)
    decisions={r['entity_id']:r for r in priority+rest}
    # Output normalized aliases with unique per-entity language/surface key; preserve every input id and explicit duplicate disposition.
    seen=set();counts=C.Counter();alias_out=[]
    for a in sorted(all_alias,key=lambda x:(x['entity_id'],x['lang'],key(x['alias_text']),not x['verified'],x['self_check']!='PASS',x['alias_id'])):
        i=a['entity_id'];r=decisions[i];t=norm(a['alias_text']);k=(i,a['lang'],key(t));f=[]
        if t!=a['alias_text']:f.append('NORMALIZED')
        if k in seen:f.append('DUPLICATE_AFTER_NORMALIZATION')
        seen.add(k)
        if len(idx[(a['lang'],key(t))])>1:f.append('CONTEXT_REQUIRED')
        if a['lang']=='zh' and not a['verified']:f.append('SUGGESTED_NOT_CANONICAL')
        if r['bucket']=='reference_only':b='reference_only'
        elif 'DUPLICATE_AFTER_NORMALIZATION' in f:b='duplicate_hold'
        elif a['cleaning_v1']['bucket']!='priority_review':b='hold'
        elif a['lang']=='zh' and r['bucket']!='priority_dictionary_candidate':b='hold'
        elif a['lang']=='zh':b='priority_zh_candidate'
        else:b='my_en_lookup_candidate'
        counts[b]+=1
        alias_out.append(dict(alias_id=a['alias_id'],entity_id=i,lang=a['lang'],text=t,bucket=b,flags=f,source_id=a['source_id'],source_record_id=a['source_record_id'],group_id=g2[i],surface_entity_count=len(idx[(a['lang'],key(t))]),provenance=a['cleaning_v1']['provenance'],training_eligible=False))
    dump(out/'aliases.normalized_review.jsonl',alias_out)
    # Resolve only exact normalized joins; no generated alias IDs or promotion.
    resolved=[];unresolved=[]
    for a in missing:
        i=a['entity_id'];k=(i,a['lang_inferred'],key(a['alias_text']));matches=[x['alias_id'] for x in A[i] if (x['entity_id'],x['lang'],key(x['alias_text']))==k]
        r=dict(entity_id=i,lang=a['lang_inferred'],text=norm(a['alias_text']),matched_alias_ids=matches,canonical_match=key(a['alias_text'])==key(E[i].get(a['lang_inferred']+'_name','')),provenance=a['cleaning_v1']['provenance'],training_eligible=False)
        (resolved if matches else unresolved).append(r)
    dump(out/'embedded_alias.exact_reconciled.jsonl',resolved);dump(out/'embedded_alias.unresolved.jsonl',unresolved)
    dump(out/'ambiguity_index.v2.jsonl',({'lang':l,'surface':s,'entity_ids':sorted(ids),'binding':'NEEDS_CONTEXT'} for (l,s),ids in sorted(idx.items()) if len(ids)>1))
    dump(out/'split_groups.unassigned.jsonl',({'group_id':g2[ids[0]],'entity_ids':ids,'split':'UNASSIGNED'} for ids in sorted(merged.values(),key=lambda a:a[0])))
    dump(out/'qid_collisions.review.jsonl',({'qid':q,'entity_ids':ids,'disposition':'REVIEW_SAME_ITEM_DIFFERENT_ADMIN_LEVEL_OR_IDENTITY'} for q,ids in sorted(collisions.items())))
    # Translation and disambiguation follow entity review. Keep source row and expected answer; no silent rewrites.
    tx=[];ds=[]
    for p in sorted(src.glob('translations.*.jsonl')):
        for x in load(p):
            r=decisions[x['entity_id']];b='priority_semantic_review' if x['cleaning_v1']['bucket']=='priority_review' and r['bucket']=='priority_dictionary_candidate' else 'reference_only' if r['bucket']=='reference_only' else 'hold'
            tx.append(dict(x,cleaning_v2=dict(bucket=b,group_id=r['group_id'],entity_review=r['bucket'],training_eligible=False,semantic_verified=False)))
    for p in sorted(src.glob('disambiguation.*.jsonl')):
        for x in load(p):
            ids=x['candidate_entity_ids'];rs=[decisions[i] for i in ids];assert len({r['group_id'] for r in rs})==1
            full=idx.get((x['lang'],key(x['surface_form'])),set());outside=sorted(full-set(ids));f=[]
            if outside:f.append('ADDITIONAL_EXACT_SURFACE_CANDIDATES_REVIEW')
            b='reference_only' if any(r['bucket']=='reference_only' for r in rs) else 'priority_semantic_review' if x['cleaning_v1']['bucket']=='priority_review' and all(r['bucket']=='priority_dictionary_candidate' for r in rs) and not outside else 'hold'
            ds.append(dict(x,cleaning_v2=dict(bucket=b,group_id=rs[0]['group_id'],additional_exact_surface_candidates=outside,flags=f,training_eligible=False,semantic_verified=False)))
    assert len(tx)==416 and len(ds)==1195
    dump(out/'translations.review.jsonl',tx);dump(out/'disambiguation.review.jsonl',ds)
    report=dict(scope='PRIORITY950_INTERNAL_SOURCE_LINKAGE_THEN_FULL_CORPUS_V2_NO_TRAIN_ADMISSION',priority_processed=len(priority),priority_counts=dict(C.Counter(r['bucket'] for r in priority)),priority_sources=dict(C.Counter(r['source_id'] for r in priority)),priority_flags=dict(C.Counter(f for r in priority for f in r['flags'])),all_entity_counts=dict(C.Counter(r['bucket'] for r in decisions.values())),remaining_processed=len(rest),aliases_count=len(alias_out),aliases_counts=dict(counts),embedded_exact_reconciled=len(resolved),embedded_unresolved=len(unresolved),qid_shared_keys=len(collisions),qid_shared_entities=len({i for ids in collisions.values() for i in ids}),ambiguity_keys=sum(len(ids)>1 for ids in idx.values()),groups=len(merged),largest_group=max(map(len,merged.values())),translations_counts=dict(C.Counter(x['cleaning_v2']['bucket'] for x in tx)),disambiguation_counts=dict(C.Counter(x['cleaning_v2']['bucket'] for x in ds)),disambiguation_additional_candidates=sum(bool(x['cleaning_v2']['additional_exact_surface_candidates']) for x in ds),external_secondary_samples=sample,source_evidence={'mimu_release':'https://www.themimu.info/place-codes','mimu_terms':'https://themimu.info/mimu-terms-conditions','mimu_workbook':'official countrywide download failed; no row-level confirmation','wikidata':'https://www.wikidata.org/wiki/Wikidata:Data_access','wikidata_full_bulk':'not retrieved'},training_admitted=0,split_assigned=0,original_preserved=True,v1_manifest_sha256=sha((src/'SHA256SUMS').read_bytes()))
    write(out/'report.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
