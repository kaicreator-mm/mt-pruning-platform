"""Consume exact independent row dispositions and prepare bounded replacements.
No model outputs, no promotion, no role reuse. Stop review of each queue on quota.
"""
import collections,csv,hashlib,io,json,re,sys,unicodedata
from pathlib import Path
from prepare_candidate_pool import text_sha,norm
from reconstruct_review_candidates import reconstruct
SEED='R38-R1-A01-quota-replacement-v1'
IDS=(7521934659,7521936217)
REVIEW=7521937492
QUOTA={'pilot':8,'fresh':32,'retention':16,'calibration':8,'selection':8}
DIRECTIONS=('my-zh','zh-my')
def sha(b):return hashlib.sha256(b).hexdigest()
def digits(s):
    return tuple(''.join(str(unicodedata.decimal(c)) for c in x) for x in re.findall(r'\d+',s))
def word_hint(s,lang):
    # Broad language-specific surface cues, not count semantics (e.g. Chinese 一
    # can be idiomatic and Burmese morphology can be ambiguous).
    return bool(re.search(r'[一二两三四五六七八九十百千万亿零〇]' if lang=='zh' else r'တစ်|နှစ်|သုံး|လေး|ငါး|ခြောက်|ခုနစ်|ရှစ်|ကိုး|ဆယ်|ရာ|ထောင်|သောင်း|သိန်း|သန်း',s))
def build(root,src):
    a=root/'docs/research/r38-r1/a01'
    pool=json.loads((a/'public-candidate-pool.json').read_text())
    rows=reconstruct(root,src)
    result=[];receipts={}
    for receipt in (*IDS,REVIEW):
        b=(src/f'review-{receipt}.md').read_bytes()
        receipts[str(receipt)]=sha(b)
        txt=b.decode()
        assert '728b44b27b6dd7074750a9cedc1f6e7ce728fc16' in txt
        if receipt==REVIEW:
            assert 'PROPOSED_NEW_EVAL_ROLE_ROWS=107/144' in txt and 'FINAL_ADMITTED_NEW_DATA=0' in txt
            continue
        tables=re.findall(r'```tsv\n(.*?)\n```',txt,flags=re.S)
        assert len(tables)==1
        for x in csv.DictReader(io.StringIO(tables[0]),delimiter='\t'):
            idx=int(x['i']);r=rows[idx]
            assert x['group']==r['group'] and x['id']==r['id'] and x['direction']==r['direction'] and x['original_role']==r['role']
            assert x['source_sha256']==r['source_sha256'] and x['reference_sha256']==r['reference_sha256']
            assert x['disposition'] in ('ACCEPT_RESEARCH_REFERENCE','HOLD','REJECT','NOT_REVIEWED_RESERVE')
            assert x['proposed_final_role']=='NONE' or x['disposition']=='ACCEPT_RESEARCH_REFERENCE'
            if x['proposed_final_role']!='NONE':
                assert x['proposed_final_role']==(r['role'] if r['corpus']=='OmniL2L' else 'retention')
            result.append(dict(x,review_receipt=f'#69/{receipt}'))
    assert len(result)==174 and sorted(int(x['i']) for x in result)==list(range(174))
    tally=collections.Counter(x['disposition'] for x in result)
    assert tally=={'ACCEPT_RESEARCH_REFERENCE':108,'HOLD':47,'REJECT':15,'NOT_REVIEWED_RESERVE':4}
    chosen=[x for x in result if x['proposed_final_role']!='NONE']
    assert len(chosen)==107 and len({x['group'] for x in chosen})==107
    counts=collections.Counter((x['direction'],x['proposed_final_role']) for x in chosen)
    gaps={(d,r):n-counts[d,r] for d in DIRECTIONS for r,n in QUOTA.items()}
    assert gaps=={('my-zh','pilot'):2,('my-zh','fresh'):11,('my-zh','retention'):0,('my-zh','calibration'):3,('my-zh','selection'):1,('zh-my','pilot'):4,('zh-my','fresh'):9,('zh-my','retention'):1,('zh-my','calibration'):2,('zh-my','selection'):4}
    assert sum(gaps.values())==37
    raw=(src/'burmese-chinese.csv').read_bytes();assert sha(raw)==pool['source']['csv_sha256']
    pairs=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    reserved={x['group']:x for x in pool['reserve']}
    assert len(reserved)==452 and not set(reserved)&{x['group'] for x in result}
    # Lexical and quantity clues are merely ranking heuristics, not bilingual review.
    # Fixed round-robin across role-direction cells for fair access to scarce numeric examples.
    requests=[]
    for d in DIRECTIONS:
        for r in QUOTA:
            if gaps[d,r]:requests.append((d,r,gaps[d,r],2*gaps[d,r]+1))
    queues=collections.defaultdict(list);available=set(reserved)
    for level in range(max(x[3] for x in requests)):
        for d,role,need,cap in requests:
            if level>=cap:continue
            src_lang,tgt_lang=d.split('-');col={'my':'burmese','zh':'chinese'}
            def read(g):
                r=reserved[g];x=pairs[r['row']-1]
                s=x[col[src_lang]].strip();t=x[col[tgt_lang]].strip()
                assert text_sha(s)==r[src_lang+'_sha256'] and text_sha(t)==r[tgt_lang+'_sha256']
                return s,t
            def rank(g):
                s,t=read(g);sd,td=digits(s),digits(t)
                # first prefer numbers aligned at explicit surface; then ordinary text;
                # unmatched numeric form may be legitimate, but put late for review.
                words=word_hint(s,src_lang) and word_hint(t,tgt_lang)
                score=0 if sd and sd==td else 1 if words and not sd and not td else 2 if not sd and not td else 3
                # after first two positions prefer ordinary text for non-retention;
                # equal numbers or lexical cues still eligible, not semantic labels.
                if level>=2 and role!='retention':score=0 if not sd and not td and not words else 1 if sd and sd==td or words and not sd and not td else 2
                return (score,text_sha(SEED+':'+d+':'+role+':'+str(level)+':'+g))
            g=min(available,key=rank);available.remove(g);rr=reserved[g];s,t=read(g)
            queues[d,role].append({'group':g,'source_id':str(rr['row']),'row':rr['row'],'direction':d,'proposed_role':role,'queue_position':level+1,'source_sha256':text_sha(s),'reference_sha256':text_sha(t),'source_normalized_sha256':text_sha(norm(s)),'reference_normalized_sha256':text_sha(norm(t)),'surface_digits_source':bool(digits(s)),'surface_digits_reference':bool(digits(t)),'surface_decimal_sequences_equal':bool(digits(s)) and digits(s)==digits(t),'paired_number_word_hint':word_hint(s,src_lang) and word_hint(t,tgt_lang),'status':'CANDIDATE_ONLY_REPLACEMENT_NOT_REVIEWED'})
    queue=[{'direction':d,'role':r,'vacancies':need,'max_review_candidates':cap,'candidates':queues[d,r]} for d,r,need,cap in requests]
    allc=[x for q in queue for x in q['candidates']]
    assert len(allc)==83 and len({x['group'] for x in allc})==83
    assert not {x['group'] for x in allc}&{x['group'] for x in pool['candidates']}
    return {'status':'ACTUAL_INDEPENDENT_LEDGER_BOUND_REPLACEMENT_QUEUE_NOT_ADMISSION','review_refs':[f'#69/{x}' for x in (*IDS,REVIEW)],'review_body_sha256':receipts,'review_tally':dict(tally),'inherited_proposed_rows':chosen,'all_reviewed_or_reconstructed_exposure':result,'required_quota':QUOTA,'shortfalls':[{'direction':d,'role':r,'required':QUOTA[r],'proposed':counts[d,r],'missing':n} for (d,r),n in gaps.items()],'queue_seed':SEED,'queue_rule':'83 reserved candidates exclusively from unassigned Omni pool; pre-output fixed round-robin; explicit matching decimal sequences and then paired numeral-word lexical clues prioritized for first two slots, then ordinary for non-retention; review each queue in order only until its exact vacancy count is filled; HOLD/REJECT excluded, unread candidates remain isolated; no cross-role swap or optional-panel reuse. Digits not semantic proof.','queues':queue,'counts':{'reviewed_or_reconstructed':174,'accepted_independent_reference':108,'inherited_proposed':107,'vacancies':37,'replacement_queue_candidates':83,'unassigned_remaining':len(available),'new_admitted':0},'holds':['Independent actual bilingual review for replacement candidates and adequate source-grounded coverage.','Omni provenance scope and custody separation require explicit disposition; prior R37.1 #13 deferral not automatically R38 authorization.','Final exact binding/role/exposure, current request/token hashes, independent task acceptance.']}
if __name__=='__main__':print(json.dumps(build(Path(__file__).resolve().parents[3],Path(sys.argv[1])),ensure_ascii=False,indent=2,sort_keys=True))
