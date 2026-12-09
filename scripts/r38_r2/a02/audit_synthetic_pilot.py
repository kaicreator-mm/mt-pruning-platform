"""Quarantine-only intake. No model, text export, or role assignment."""
import argparse, collections as C, hashlib, itertools, json, pathlib as P, unicodedata as U

BATCH='PILOT200-V1'
SCHEMA='r38-r2-synthetic-pilot-v1'
CATEGORIES=('日常沟通','购物与价格','交通与出行','办公与业务','设备与技术操作','时间日期与数量','实体与称谓','否定及条件','歧义短语及词义选择','跨句指代与长句')
FIELDS=set('schema_version batch_id group_id record_id variant direction category length_bucket source_text target_text contrast_feature semantic_invariants ambiguity_note origin role reference_status generator_model self_check'.split())
PIN='d21df01a7c2e625d0c6d2706ac6c14230819ce6ebf0ac264e19bbab78051ecc0'
FILES=tuple(f'pilot-{i:02}.jsonl' for i in range(1,5))
def digest(b): return hashlib.sha256(b).hexdigest()
def norm(s): return ''.join(c for c in U.normalize('NFKC',s).casefold() if U.category(c)[0] not in 'PZC')
def th(s): return digest(norm(s).encode())
def require(ok,msg):
    if not ok: raise ValueError(msg)
def pairs(p):
    out={}
    for k,v in p:
        require(k not in out,'duplicate JSON key')
        out[k]=v
    return out
def loads(s):
    def bad(x): raise ValueError('nonstandard JSON constant')
    return json.loads(s,object_pairs_hook=pairs,parse_constant=bad)
def filebytes(p,limit):
    require(p.is_file() and not p.is_symlink(),f'missing/unsafe file: {p.name}')
    require(p.stat().st_size<=limit,f'oversize file: {p.name}')
    return p.read_bytes()
def language(s,lang):
    if lang=='zh': return any('CJK UNIFIED IDEOGRAPH' in U.name(c,'') for c in s)
    return any(0x1000<=ord(c)<=0x109f or 0xaa60<=ord(c)<=0xaa7f or 0xa9e0<=ord(c)<=0xa9ff for c in s)
def grams(s): return {s[i:i+3] for i in range(len(s)-2)}
def checkrow(r):
    require(isinstance(r,dict) and set(r)==FIELDS,'invalid record fields')
    require(all(isinstance(v,str) for k,v in r.items() if k!='semantic_invariants'),'nonstring field')
    require(isinstance(r['semantic_invariants'],list) and all(isinstance(x,str) and x.strip() for x in r['semantic_invariants']),'invalid invariants')
    require(r['schema_version']==SCHEMA and r['batch_id']==BATCH,'wrong schema/batch')
    g=r['group_id'];require(len(g)==4 and g[0]=='G' and g[1:].isascii() and g[1:].isdigit() and 1<=int(g[1:])<=200,'bad group ID')
    i=int(g[1:])-1;d='zh-my' if i<100 else 'my-zh'
    require(r['variant'] in ('A','B') and r['record_id']==g+'-'+r['variant'],'bad record identity')
    require(r['direction']==d and r['category']==CATEGORIES[(i%100)//10],'wrong direction/category')
    require(r['length_bucket'] in ('short','medium','long'),'invalid length bucket')
    require(r['origin']=='gemini_synthetic' and r['role']=='QUARANTINE_CANDIDATE_ONLY' and r['reference_status']=='UNVERIFIED_SYNTHETIC','invalid provenance/role')
    require(r['self_check'] in ('PASS','UNCERTAIN') and bool(r['generator_model'].strip()) and bool(r['contrast_feature'].strip()),'invalid model/check/contrast')
    for field,lang in zip(('source_text','target_text'),d.split('-')):
        s=r[field];require(s.strip() and len(s)<=4096 and all(U.category(c) not in ('Cc','Cs') and c!='\ufffd' for c in s),f'invalid text: {field}')
        require(language(s,lang) and norm(s),f'missing expected script: {field}')
    return r
def audit(folder,contract):
    contract_bytes=filebytes(contract,8<<20);require(digest(contract_bytes)==PIN,'historical metadata pin mismatch')
    old=loads(contract_bytes.decode('utf-8'))['rows'];require(len(old)==254,'wrong historical count')
    historical={r[k] for r in old for k in ('source_normalized_sha256','reference_normalized_sha256','target_normalized_sha256') if r.get(k)}
    mraw=filebytes(folder/'manifest.json',1<<20);m=loads(mraw.decode('utf-8'))
    require(isinstance(m,dict) and m.get('batch_id')==BATCH,'wrong manifest batch')
    require(m.get('group_count')==200,'manifest group_count incomplete')
    # The human taskbook permits explicit actual file lists. Require filename and count binding.
    require(isinstance(m.get('files'),list) and len(m['files'])==4,'manifest files missing')
    require(all(isinstance(x,dict) for x in m['files']),'manifest files must be objects')
    require({x.get('name') for x in m['files']}==set(FILES),'manifest names mismatch')
    expected={x['name']:x for x in m['files']}
    records=[];group_file={};seen=set();hashes={}
    for fn in FILES:
        raw=filebytes(folder/fn,8<<20);hashes[fn]=digest(raw)
        lines=raw.decode('utf-8').splitlines()
        require(len(lines)==100 and expected[fn].get('rows')==100,'incomplete file: '+fn)
        if expected[fn].get('sha256') is not None: require(expected[fn]['sha256']==hashes[fn],'manifest hash mismatch')
        groups=set()
        for line in lines:
            r=checkrow(loads(line));g=r['group_id'];rid=r['record_id']
            require(rid not in seen,'duplicate record ID');seen.add(rid)
            require(group_file.setdefault(g,fn)==fn,'split group across files')
            groups.add(g);records.append(r)
        require(len(groups)==50,'wrong per-file group count')
    by=C.defaultdict(list)
    for r in records:by[r['group_id']].append(r)
    require(len(by)==200 and all({x['variant'] for x in rr}=={'A','B'} and len(rr)==2 for rr in by.values()),'invalid pair coverage')
    group_counts=C.Counter((rr[0]['direction'],rr[0]['category'],rr[0]['length_bucket']) for rr in by.values())
    require(all(rr[0]['length_bucket']==rr[1]['length_bucket'] for rr in by.values()),'pair length-bucket mismatch')
    # Approximate length quotas are reported, not silently promoted to a semantic check.
    exact=set();history=set();near=set();within_identical=set()
    normalized=[]
    for r in records:
        pair={lang:norm(r[f]) for lang,f in zip(r['direction'].split('-'),('source_text','target_text'))}
        for t in pair.values():
            if digest(t.encode()) in historical:history.add(r['group_id'])
        normalized.append((r['group_id'],r['record_id'],pair,{lang:grams(t) for lang,t in pair.items()}))
    for (g,a,p,pg),(h,b,q,qg) in itertools.combinations(normalized,2):
        if g==h:
            if any(p[k]==q[k] for k in p):within_identical.add(g)
            continue
        for k in p:
            if p[k]==q[k]:exact.add(tuple(sorted((g,h))))
            elif min(len(p[k]),len(q[k]))>=12 and len(pg[k]&qg[k])/max(len(pg[k]|qg[k]),1)>=.8:
                near.add(tuple(sorted((g,h))))
    uncertain=sum(r['self_check']=='UNCERTAIN' for r in records)
    require(m.get('uncertain_count')==uncertain,'manifest uncertain count mismatch')
    return {'status':'QUARANTINE_FORMAT_COMPLETE_REVIEW_REQUIRED','batch_id':BATCH,'groups':len(by),'records':len(records),'file_sha256':hashes,'manifest_sha256':digest(mraw),'historical_metadata_sha256':digest(contract_bytes),'direction_groups':dict(C.Counter(rr[0]['direction'] for rr in by.values())),'category_length_groups':{'/'.join(k):v for k,v in sorted(group_counts.items())},'cross_group_exact_or_reverse_pairs':sorted(exact),'cross_group_near_pairs':sorted(near),'within_group_identical_side_groups':sorted(within_identical),'historical_normalized_hash_hit_groups':sorted(history),'uncertain_records':uncertain,'new_admitted_groups':0,'new_model_requests':0,'new_updates':0,'limits':'Script-presence is not Zawgyi detection or language quality. Exact/near checks only across pilot and pinned 254 metadata rows (historical exact only), not complete historical/private semantic clearance. Rights, group independence and independent bilingual review pending. No held raw text read. No training or evaluation admission.'}
def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=P.Path);p.add_argument('contract',type=P.Path);p.add_argument('output',type=P.Path);a=p.parse_args()
    result=audit(a.folder,a.contract)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
if __name__=='__main__':main()
