"""Consolidate actual public ALT fit-only prescreen receipts without importing raw text.
NOT a qualification generator. No private panel, model, or training access."""
import collections as C
import hashlib as H
import json
import pathlib as P
import sys

def sha(b): return H.sha256(b).hexdigest()
def read(path): return json.loads(P.Path(path).read_text())
def make(batch1,batch2,meta,thirdmeta,thirdtext,labels,provenance,roles):
    meta=read(meta)['rows']; byid={x['id']:x for x in meta}
    assert len(byid)==320
    provenance=read(provenance); fp={x['id']:x for x in provenance['rows']}
    assert len(fp)==64
    roles=read(roles); reserved={x for v in roles['article_roles'].values() for x in v}
    assert len(reserved)==286
    out=[]
    for idx,(file,cid) in enumerate(((batch1,7488173143),(batch2,7488444267)),1):
        b=P.Path(file).read_text()
        rows=[x.split('|')[1:-1] for x in b.splitlines() if x.startswith('|SNT.')]
        assert len(rows)==64
        for row in rows:
            i,dr,status,reason=row[:4]
            if idx==1:
                v=fp[i]; s,t=v['source_sha256'],v['human_reference_sha256']
            else: s,t=row[4:6]
            assert byid[i]['direction']==dr
            out.append(dict(id=i,direction=dr,batch=idx,disposition=status,reason=reason,source_sha256=s,reference_sha256=t,receipt='issue48/comment'+str(cid)))
    mbytes=P.Path(thirdmeta).read_bytes()
    assert sha(mbytes)=='0fcc30545ed954e9d5938f9534aa5a311aba419cc45719ec8de06097215a4b82'
    m=json.loads(mbytes)
    raw=[json.loads(x) for x in P.Path(thirdtext).read_text().splitlines()]
    lab=[x.split('\t') for x in P.Path(labels).read_text().splitlines()]
    assert len(m)==len(raw)==len(lab)==24
    for a,b,c in zip(m,raw,lab):
        i,status,reason=c
        assert a['id']==b['id']==i and a==byid[i] and a['direction']=='zh-my'
        assert sha(b['source'].encode())==b['source_sha256'] and sha(b['target'].encode())==b['reference_sha256']
        out.append(dict(id=i,direction='zh-my',batch=3,disposition=status,reason=reason,source_sha256=b['source_sha256'],reference_sha256=b['reference_sha256'],receipt='issue48/comment7488593678; actual job job_01M98N5W4V00M58E9NBDQ9BDJB'))
    assert len(out)==len({x['id'] for x in out})==152
    articles=set()
    for x in out:
        a=byid[x['id']]
        assert a['direction']==x['direction'] and a['article'] not in articles|reserved
        articles.add(a['article'])
        assert all(len(x[k])==64 and all(c in '0123456789abcdef' for c in x[k]) for k in ('source_sha256','reference_sha256'))
        assert x['disposition'] in ('PROVISIONAL_ACCEPT','HOLD','REJECT')
        x.update(article=a['article'],tokens=a['tokens'],response_tokens=a['response_tokens'],token_record_sha256=a['token_record_sha256'],formal_status='NOT_ADMITTED')
    counts={d:dict(C.Counter(x['disposition'] for x in out if x['direction']==d)) for d in ('zh-my','my-zh')}
    assert counts=={'zh-my':{'PROVISIONAL_ACCEPT':35,'HOLD':29,'REJECT':24},'my-zh':{'PROVISIONAL_ACCEPT':32,'HOLD':23,'REJECT':9}}
    # Keep all provisional candidates for independent review, do not silently
    # transform selection into frozen schedule. No text or model output based ranking.
    candidates={d:sorted([x['id'] for x in out if x['direction']==d and x['disposition']=='PROVISIONAL_ACCEPT'],key=lambda i:sha(('R37-D02-fit-v1:'+i).encode())) for d in counts}
    return {'status':'ACTUAL_152_PRESCREEN_CAPACITY_MET_FORMAL_QUALIFICATION_HOLD','rows':out,'counts':counts,'batch03_counts':dict(C.Counter(x['disposition'] for x in out if x['batch']==3)),'provisional_candidates_for_independent_review':candidates,'formal_fit_admitted':0,'common_eval_qualified':0,'N01_qualified':0,'private_custody':'NOT_ESTABLISHED','identity_checks':{'unique_rows':152,'unique_articles':len(articles),'reserved_article_overlap':len(articles&reserved),'metadata_file_sha256':sha(P.Path(meta_path).read_bytes()) if False else None},'limits':['Controller batch03 LLM bilingual prescreen is not independent bilingual qualification. Prior independent data-author prescreen receipts also provisional.','No all-history near-duplicate or reverse/variant clearance asserted for combined pool. No protected controls or reserved evaluation/challenge content opened.','All 67 provisional candidates may be sent to independent reviewer; preserve 52 HOLD and 33 REJECT. Do not assume any provisional candidate passes.','No actual common contract instance, trainable set, selected schedule, independent custody or extra donor training authority frozen. D03 remains not admitted.','Stop routine fit replenishment now provisional minimum reached; replenish only against actual independent rejection and fixed role rules.']}
if __name__=='__main__':
    args=sys.argv[1:]
    result=make(*args[:-1])
    result['identity_checks']['metadata_file_sha256']=sha(P.Path(args[2]).read_bytes())
    P.Path(args[-1]).write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
    print(result['status'],json.dumps(result['counts'],ensure_ascii=False))
