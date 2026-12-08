"""Source-host CPU-only evidence: current pinned assets, historical fit reconstruction, public ALT overlap.
No private controls, no model loading, no raw text in results.
"""
import collections,csv,hashlib,io,json,os,pathlib,subprocess,sys,time,unicodedata,zipfile
from pathlib import Path
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def text_sha(s):return hashlib.sha256(s.encode()).hexdigest()
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if unicodedata.category(c)[0] not in 'PZC')
def grams(s):return {s[i:i+3] for i in range(len(s)-2)} if len(s)>=3 else {s}
def readj(p):return json.loads(p.read_text())
def overlap(candidates, historical):
    # Same-language comparisons, length-based exact Jaccard upper bound.
    cn=[norm(s) for _,s in candidates]
    cg=[grams(s) for s in cn]
    idx=collections.defaultdict(list)
    exact=collections.defaultdict(list)
    for i,g in enumerate(cg):
        if not cn[i]:raise ValueError('empty candidate')
        exact[cn[i]].append(i)
        for token in g:idx[token].append(i)
    collisions={}
    compared=0
    for tag,txt in historical:
        s=norm(txt)
        if not s:continue
        g=grams(s)
        matched=set(exact.get(s,[]))
        counts=collections.Counter(i for token in g for i in idx.get(token,()) if 5*min(len(g),len(cg[i]))>=4*max(len(g),len(cg[i])))
        for i,c in counts.items():
            compared+=1
            if 5*c>=4*(len(g)+len(cg[i])-c):matched.add(i)
        for i in sorted(matched):
            k=candidates[i][0]; c=len(g&cg[i]); denom=len(g|cg[i])
            record={'public_group':k,'historical_id':tag,'similarity':c/denom if denom else 1.0,'exact_normalized':s==cn[i]}
            if k not in collisions or record['similarity']>collisions[k]['similarity']:collisions[k]=record
    return sorted(collisions.values(),key=lambda x:x['public_group']),compared
def main(stage):
    t=time.monotonic()
    root=Path.home()/'.cache/mt-pruning'
    c=readj(stage/'common-research-contract.json')
    pool=readj(stage/'public-candidate-pool.json')
    assert pool['counts']['admitted']==0
    # Verify only named, previously qualified research fit sources; no new teacher.
    fit=subprocess.run([sys.executable,str(stage/'check_fit_reconstruction.py'),str(stage),str(root)],capture_output=True,text=True,check=True)
    fit_result=json.loads(fit.stdout)
    assert fit_result['fit_verified']==110 and fit_result['status']=='PASS'
    model=[]
    for key in ('student','teacher','mask'):
        v=c['models'][key];p=Path(v['host_path'])
        actual=digest(p)
        model.append({'kind':key,'sha256':actual,'expected_sha256':v['sha256'],'match':actual==v['sha256'],'bytes':p.stat().st_size})
    tokenizer=c['models']['tokenizer'];td=Path(tokenizer['host_path'])
    for name,key in [('tokenizer.json','tokenizer_json_sha256'),('tokenizer_config.json','tokenizer_config_sha256')]:
        a=digest(td/name);model.append({'kind':name,'sha256':a,'expected_sha256':tokenizer[key],'match':a==tokenizer[key]})
    native=c['runtime']['native'];nd=Path(native['binary_directory'])
    for name,expected in native['hashes'].items():
        if isinstance(expected,dict):expected=expected['sha256']
        a=digest(nd/name);model.append({'kind':name,'sha256':a,'expected_sha256':expected,'match':a==expected})
    archive=root/'r29-alt-pilot-v1/ALT-Parallel-Corpus-20191206.zip'
    assert digest(archive)==c['artifacts']['corpus']['sha256']
    train=root/'r29-alt-pilot-v1/URL-train.txt'
    assert digest(train)=='d57d680eebc9823b65c74c5de95320f17c3a5ead94bfa66a6849f3ed0cdd411a'
    train_ids={l.split('\t',1)[0].strip().removeprefix('URL.') for l in train.read_text(encoding='utf-8-sig').splitlines() if l.startswith('URL.')}
    assert len(train_ids)==1698
    # Public original TRAIN articles only. Never load official held/private native200 or #13 files.
    corp={}
    with zipfile.ZipFile(archive) as z:
        for lang in ('zh','my'):
            values={}
            for line in z.read('ALT-Parallel-Corpus-20191206/data_'+lang+'.txt').decode('utf-8-sig').splitlines():
                if '\t' not in line:continue
                ident,txt=line.split('\t',1)
                fields=ident.split('.')
                if len(fields)>=3 and fields[1] in train_ids:values[ident]=txt.strip()
            corp[lang]=values
    # Add exact historically admitted fit targets from the lawful source files used above.
    # Source panel supplies source/reference; historical teacher outputs remain training-only.
    expected=readj(stage/'conditional-fit-binding.json')['conditional_selected']
    panel=readj(root/'r30-distill-v3/panels/alt-train480.json')['rows']
    panel_by={r['alt_id']:r for r in panel}
    teacher={r['id']:r for r in (json.loads(l) for l in (root/'r30-teacher-alt480-v1/K128q4/runs.jsonl').open()) if not r['repeat']}
    historical={lang:[('ALT_TRAIN:'+i,s) for i,s in corp[lang].items()] for lang in ('zh','my')}
    for r in expected:
        src,tgt=r['direction'].split('-');p=panel_by[r['id'].removeprefix('t:')]
        historical[src].append(('FIT_SOURCE:'+r['id'],p['source']))
        historical[tgt].append(('FIT_REFERENCE:'+r['id'],p['reference']))
        if r['target_kind']=='LOCAL_K128_ALT_DISTILLATION':
            historical[tgt].append(('FIT_TARGET:'+r['id'],teacher[r['id']]['text']))
    raw=(stage/'burmese-chinese.csv').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==pool['source']['csv_sha256']
    pairs=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    # All component members checked, not just representative, with group-level collision disposition.
    group_members={row:g['group'] for g in pool['groups'] for row in g['rows']}
    collisions={};stats={}
    for lang,col in [('my','burmese'),('zh','chinese')]:
        items=[(group_members[i],(pairs[i-1][col] or '').strip()) for i in sorted(group_members)]
        result,compared=overlap(items,historical[lang])
        collisions[lang]=result;stats[lang]={'candidate_rows':len(items),'historical_strings':len(historical[lang]),'jaccard_pairs_compared':compared,'groups_with_collision':len(result)}
    excluded=set(x['public_group'] for v in collisions.values() for x in v)
    hits=collections.Counter((x['phase'],x['role'],x['direction']) for x in pool['candidates'] if x['group'] in excluded)
    result={'status':'ACTUAL_CPU_WITNESS_NOT_DATA_ADMISSION','asset_matches':model,'all_asset_identities_match':all(x['match'] for x in model),'fit_reconstruction':fit_result,'public_alt_overlap':{'train_articles':len(train_ids),'metrics':stats,'collisions':collisions,'collision_group_count':len(excluded),'affected_assigned_roles':[{'phase':k[0],'role':k[1],'direction':k[2],'count':v} for k,v in sorted(hits.items())],'limits':'Public ALT official train and admitted fit targets only; no official held text, private #13, native200, all other historical corpora, semantic paraphrases or source lineage proof. All component members compared same-language both roles. No raw text printed.'},'wall_seconds':round(time.monotonic()-t,3),'gpu_minutes':0,'model_execution':'NOT_RUN','new_data_admission':0}
    print(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True))
    if not result['all_asset_identities_match']:raise SystemExit(2)
if __name__=='__main__':main(Path(sys.argv[1]))
