"""Actual public-source metadata qualification, no semantic or private-control admission."""
from __future__ import annotations
import collections,csv,hashlib,io,json,re,sys,unicodedata
from pathlib import Path

REV='e8b3e4f5ff71c1152769baf33784d3ba62ec7df2'
CSV_SHA='4947fa6b539b5979a0f6dea47707a3c93468080e25b8af3e0940cd1c83153f82'
CARD_SHA='5f7c412186c4a741ff29f8a9198659b82ecf5800b8f5acf016ee4ed7a095c41c'
CORPUS='https://huggingface.co/datasets/kalixlouiis/OmniL2L-Myanmar-Chinese'
SEED='R38-R1-A01-candidate-role-v1'
CORE={'pilot':8,'fresh':32,'retention':16,'calibration':8,'selection':8}
OPTIONAL={'D02':{'fresh':32,'retention':16},'P01':{'fresh':32,'retention':16},'X02':{'fresh':32,'retention':16},'J01':{'fresh':32,'retention':16}}
DIRECTIONS=('my-zh','zh-my')
def sha(data):return hashlib.sha256(data).hexdigest()
def text_sha(x):return sha(x.encode('utf-8'))
def norm(x):return ''.join(c for c in unicodedata.normalize('NFKC',x).casefold() if unicodedata.category(c)[0] not in 'PZC')
def grams(x):return {x[i:i+3] for i in range(len(x)-2)} if len(x)>=3 else {x}
def read_json(root,path):return json.loads((root/path).read_text())
def historical(root,source_dir):
    b='docs/research/r37/d02/'
    f=read_json(root,b+'conditional-fit-binding.json')['conditional_selected']
    e=read_json(root,b+'evaluation-panel.json')
    rp=read_json(root,b+'common-role-proposal.json')
    n=read_json(root,'docs/research/r37/n01/proposed-source-role-commitment.json')
    led=(source_dir/'r37-exposure-ledger.md').read_bytes()
    nt=(source_dir/'r37-n01-freeze.md').read_bytes()
    txt=led.decode()
    # Only explicit rows in the exact exposure ledger, not numbers in prose.
    table=[]
    for line in txt.splitlines():
        parts=[x.strip() for x in line.strip().strip('|').split('|')]
        if len(parts)==7 and parts[0].isdigit() and re.fullmatch(r'SNT\.\d+\.\d+(?:-\d+)?',parts[2]):
            assert all(re.fullmatch('[a-f0-9]{64}',x) for x in parts[4:6])
            table.append(parts)
    assert len(table)==253 and len({x[3] for x in table})==167
    match=re.search(r'18 unused joint reserve identities \(([^)]+)\)',txt)
    assert match
    unused=set(x.strip() for x in match.group(1).split(','))
    assert len(unused)==18
    reserve=set(rp['unassigned_shared_reserve'])
    attempted={x[3] for x in table}
    fit_articles={x['article'] for x in f}
    old_eval={x['article'] for x in e}
    n_reserved=set().union(*(set(v) for k,v in n['article_roles'].items() if k!='unassigned_reserve'))
    # Explicit exposure/reservation includes the two N01 replacements.
    known_excluded=attempted|fit_articles|old_eval|n_reserved|{'7939','187937'}|set().union(*(set(v) for v in rp['eval_article_roles'].values()))
    assert unused<=reserve and not unused&known_excluded
    raw_hashes={x for r in f+e for k,x in r.items() if k in ('source_sha256','reference_sha256','target_sha256','human_reference_sha256') and isinstance(x,str)}
    raw_hashes.update(x for t in table for x in t[4:6])
    raw_hashes.update(re.findall(r'(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])',nt.decode()))
    return raw_hashes,{'prior_reserve_total':len(reserve),'only_final_eval_exclusion_remaining':len(reserve-old_eval-fit_articles),'actual_d02_attempted_rows':len(table),'actual_d02_attempted_articles':len(attempted),'actual_unused_joint_reserve':sorted(unused),'actual_unused_count':len(unused),'n01_reserved_articles':len(n_reserved),'d02_exposure_receipt_sha256':sha(led),'n01_freeze_receipt_sha256':sha(nt),'known_exact_hashes':len(raw_hashes),'scope':'R37 selected fit, final eval, actual D02 exposure and N01 freeze only; not full history or private control clearance'}
def cluster(rows):
    """Group transitive exact or >= .80 trigram Jaccard in either language; no row is independent merely because direction changes."""
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    matches={'exact':0,'near':0}
    for lang in ('my','zh'):
        ns=[norm(r[lang]) for r in rows]; gs=[grams(x) for x in ns]; inv=collections.defaultdict(list)
        for i,(s,g) in enumerate(zip(ns,gs)):
            if not s:continue
            counts=collections.Counter(j for token in g for j in inv[token])
            for j,c in counts.items():
                if s==ns[j]:
                    union(i,j);matches['exact']+=1
                elif 5*c>=4*(len(g)+len(gs[j])-c):
                    union(i,j);matches['near']+=1
            for token in g:inv[token].append(i)
    components=collections.defaultdict(list)
    for i in range(len(rows)):components[find(i)].append(i)
    return list(components.values()),matches
def build(root,source_dir):
    raw=(source_dir/'burmese-chinese.csv').read_bytes();card=(source_dir/'README.md').read_bytes()
    assert sha(raw)==CSV_SHA and sha(card)==CARD_SHA
    assert b'license: cc-by-4.0' in card
    historical_hash,exposure=historical(root,source_dir)
    pairs=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    assert len(pairs)==1000 and set(pairs[0])=={'burmese','chinese'}
    rows=[];rejected=[]
    for i,r in enumerate(pairs,1):
        my=(r['burmese'] or '').strip();zh=(r['chinese'] or '').strip()
        reason=[]
        if not norm(my) or not norm(zh):reason.append('MISSING_OR_EMPTY')
        if not any('\u1000'<=x<='\u109f' for x in my):reason.append('MISSING_MY_SCRIPT')
        if not any('\u4e00'<=x<='\u9fff' for x in zh):reason.append('MISSING_ZH_SCRIPT')
        if text_sha(my) in historical_hash or text_sha(zh) in historical_hash:reason.append('KNOWN_R37_RAW_HASH_COLLISION')
        if reason:rejected.append({'row':i,'reasons':reason});continue
        rows.append({'row':i,'my':my,'zh':zh})
    comps,matches=cluster(rows)
    eligible=[];groups=[]
    for comp in comps:
        members=[rows[i] for i in comp]
        group='OMNIL2L:'+text_sha(REV+':'+','.join(str(r['row']) for r in members))[:24]
        # choose representative before role partition; keep all component members together
        rep=min(members,key=lambda r:text_sha(SEED+':representative:'+str(r['row'])))
        groups.append({'group':group,'rows':[r['row'] for r in members]})
        eligible.append({'group':group,'row':rep['row'],'my_sha256':text_sha(rep['my']),'zh_sha256':text_sha(rep['zh']),'my_normalized_sha256':text_sha(norm(rep['my'])),'zh_normalized_sha256':text_sha(norm(rep['zh'])),'my_chars':len(rep['my']),'zh_chars':len(rep['zh']),'component_size':len(members)})
    ranked=sorted(eligible,key=lambda x:text_sha(SEED+':role:'+x['group']))
    plans=[]
    for role,n in CORE.items():
        for d in DIRECTIONS:plans.append(('core',role,d,n))
    for branch,roles in OPTIONAL.items():
        for role,n in roles.items():
            for d in DIRECTIONS:plans.append((branch,role,d,n))
    required=sum(n for _,_,_,n in plans)
    if len(ranked)<required:raise ValueError(f'only {len(ranked)} groups, need {required}; do not reduce roles')
    out=[];cursor=0
    for phase,role,d,n in plans:
        for r in ranked[cursor:cursor+n]:
            out.append(dict(r,phase=phase,role=role,direction=d,source_sha256=r[d.split('-')[0]+'_sha256'],reference_sha256=r[d.split('-')[1]+'_sha256'],status='CANDIDATE_ONLY'))
        cursor+=n
    reserved=[dict(r,status='UNASSIGNED_EVALUATION_ONLY_CANDIDATE') for r in ranked[cursor:]]
    assert len({x['group'] for x in out+reserved})==len(ranked)
    return {'schema':'R38-R1-A01-PUBLIC-CANDIDATE-POOL-v1','status':'ACTUAL_CANDIDATE_POOL_NOT_QUALIFIED',
        'source':{'repository':CORPUS,'revision':REV,'csv_sha256':CSV_SHA,'card_sha256':CARD_SHA,'license_declared':'CC BY 4.0','attribution':'Khant Sint Heinn, OmniL2L-Myanmar-Chinese (2026)','license_url':'https://creativecommons.org/licenses/by/4.0/','declared_provenance':'public-domain daily-life conversational sources; creator claims human review','limits':'Dataset provides no per-row origin/document IDs, review records or source license chain; declared license not independent rights clearance. Do not claim human gold; no guarantee of pretraining nonoverlap.'},
        'historical_exposure':exposure,'counts':{'input_rows':len(pairs),'rejected_rows':len(rejected),'nonempty_script_valid_noncolliding_rows':len(rows),'candidate_groups':len(ranked),'near_or_exact_duplicate_rows_collapsed':len(rows)-len(ranked),'core_allocated':sum(x['phase']=='core' for x in out),'optional_eval_allocated':sum(x['phase']!='core' for x in out),'unassigned':len(reserved),'admitted':0},'within_corpus_similarity_matches':matches,
        'grouping':'NFKC/casefold remove punctuation, separator, control; exact or same-language character trigram Jaccard >=.80; connected components across both languages; no original document IDs, so lexical grouping is only lower-bound variant detection. No model/output use.',
        'allocation_seed':SEED,'plans':[{'phase':p,'role':r,'direction':d,'count':n} for p,r,d,n in plans],
        'groups':groups,'rejected':rejected,'candidates':out,'reserve':reserved,
        'holds':['Independent source/reference adequacy and source-origin/rights review required.','Full nonprivate history exact/near/reverse/variant cross-corpus checks not done (source-host lease busy). Separate custodian #13 nonoverlap commitment without access to private contents as applicable to A01.','Core retention labels are proposed roles, not evidence of representative retained skills; conversational-only source does not alone establish news/fact/quantity/entity/long-context retention. Independently qualify coverage or supplement lawful data.','Optional panel assignments are reservations only; each phase needs exact JIT freeze, independently disjoint fit/calibration/screen and evaluation data. Do not train from this public candidate pool or its reserve.','No tokenizer/request/runner currentness witness; no model execution or qualified data.']}
if __name__=='__main__':
    root=Path(__file__).resolve().parents[3]
    print(json.dumps(build(root,Path(sys.argv[1])),ensure_ascii=False,indent=2,sort_keys=True))
