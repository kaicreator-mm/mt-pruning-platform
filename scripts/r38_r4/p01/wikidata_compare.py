"""Offline Wikidata source comparison; no network, no role or qualification assignment."""
import hashlib,json,re,unicodedata
from urllib.parse import urlsplit

QID=re.compile(r'Q[1-9][0-9]*\Z')
LANGS={'my':('my',),'en':('en',),'zh':('zh','zh-hans','zh-hant')}

def normalized(text,lang):
    if not isinstance(text,str) or not text.strip():
        raise ValueError('missing text')
    s=' '.join(unicodedata.normalize('NFC',text).split())
    return s.casefold() if lang=='en' else s

def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def candidate_qid(row):
    qs=row.get('claimed_qids')
    if not isinstance(qs,list) or len(qs)!=1 or not isinstance(qs[0],str) or not QID.fullmatch(qs[0]):
        raise ValueError('single valid claimed QID required')
    q=qs[0];u=urlsplit(row['source_url'])
    if row.get('source_id')!='SRC-WIKIDATA' or row.get('source_record_id')!=q or u.scheme!='https' or u.netloc!='www.wikidata.org' or u.path!='/wiki/'+q or u.query or u.fragment:
        raise ValueError('inconsistent source identity')
    return q

def compare(row,entity):
    q=candidate_qid(row)
    out={'entity_id':row['entity_id'],'requested_qid':q,'candidate_sha256':canonical_hash(row),
         'source_projection_sha256':canonical_hash(entity) if entity is not None else None,
         'source_revision':None,'language':{},'status':'HOLD_SOURCE_MISSING','training_eligible':False}
    if entity is None or 'missing' in entity:return out
    if entity.get('id')!=q:
        out['status']='HOLD_IDENTITY_OR_REDIRECT';return out
    rev=entity.get('lastrevid')
    if type(rev) is not int or rev<=0:
        out['status']='HOLD_SOURCE_REVISION';return out
    out['source_revision']=rev
    names=row['names'];labels=entity.get('labels',{});aliases=entity.get('aliases',{})
    if set(names)!=set(LANGS):raise ValueError('incomplete candidate languages')
    for lang,variants in LANGS.items():
        name=normalized(names[lang],lang);matched=[];present=False
        for tag in variants:
            for kind,entries in (('LABEL',[labels[tag]] if tag in labels else []),('ALIAS',aliases.get(tag,[]))):
                for item in entries:
                    if item.get('language')!=tag:raise ValueError('source language mismatch')
                    value=normalized(item['value'],lang);present=True
                    if value==name:matched.append({'language':tag,'kind':kind})
        status='EXACT_LABEL' if any(x['kind']=='LABEL' for x in matched) else 'EXACT_ALIAS' if matched else 'DIFFERENT' if present else 'MISSING_LANGUAGE'
        out['language'][lang]={'status':status,'matches':matched}
    all_match=all(v['status'] in ('EXACT_LABEL','EXACT_ALIAS') for v in out['language'].values())
    out['status']='THREE_LANGUAGE_SURFACE_MATCH_CONTEXT_PENDING' if all_match else 'HOLD_LANGUAGE_DIFFERENCE_OR_MISSING'
    return out

def compare_batch(rows,entities):
    seen_ids=set();seen_qids=set();out=[]
    for row in rows:
        e=row['entity_id'];q=candidate_qid(row)
        if e in seen_ids or q in seen_qids:raise ValueError('duplicate entity or QID')
        seen_ids.add(e);seen_qids.add(q)
        out.append(compare(row,entities.get(q)))
    return out
