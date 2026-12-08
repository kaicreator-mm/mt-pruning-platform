"""Pre-output, document-level TICO-19 candidate supplement; not data admission."""
import collections,csv,hashlib,io,json,re,sys,unicodedata
from pathlib import Path
from urllib.parse import urlsplit,urlunsplit
from prepare_candidate_pool import norm,grams,text_sha,cluster
REV='55d70dc0b1d1d0b2151c5e22815d823fedac3f2f'
PINS={'dev/dev.en-my.tsv':'1363a6350aa91153394c53bba25b9f96ccf837f833ab0efffad5df98ac3e9ec8','dev/dev.en-zh.tsv':'c05e8bf1f7d4366009bf6c361816ad6817f1e089ebe7b88208938c85303cf29a','test/test.en-my.tsv':'d54508e12c99f06d3ddb50d99f40a51f04590079e7a6818056190dbc4719503c','test/test.en-zh.tsv':'ee4f3b54b0d33cb084677b594ab28db2e54ad29285cff49ff817936d0b6d9fd0','README.md':'3c1979db6944369f9444ac7e9b75b2ea0aa63b9d3ea0a5f6f88430492eadb097'}
SEED='R38-R1-A01-retention-supplement-v1'
LIC={'CC BY 4.0','CC_BY-SA_3.0','CC_BY-SA_2.5'}
def sha(b):return hashlib.sha256(b).hexdigest()
def url(u):
    x=urlsplit(u.strip());return urlunsplit((x.scheme.lower(),x.netloc.lower(),x.path.rstrip('/'),x.query,''))
def digit(s):return any(c.isdecimal() for c in s)
def evidence(s):
    # Surface diagnostic, never a semantic judgment.
    return {'digit':digit(s),'chars':len(s),'has_question':any(c in s for c in '?？')}
def count_coverage(rows):
    return dict(collections.Counter(k for r in rows for k,v in evidence(r['source']).items() if k!='chars' and v))
def load(path):
    raw=path.read_bytes()
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig')),delimiter='\t'))
def build(root,source_dir):
    base=source_dir/'tico'
    for n,v in PINS.items():assert sha((base/n).read_bytes())==v
    p=json.loads((root/'docs/research/r38-r1/a01/public-candidate-pool.json').read_text())
    raw=(source_dir/'burmese-chinese.csv').read_bytes();assert sha(raw)==p['source']['csv_sha256']
    omni=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    core=[]
    for r in p['candidates']:
        if r['phase']!='core':continue
        row=omni[r['row']-1];src=row['burmese' if r['direction']=='my-zh' else 'chinese'].strip()
        assert text_sha(src)==r['source_sha256']
        core.append({'role':r['role'],'direction':r['direction'],'source':src})
    coverage=[]
    for role,d in sorted({(x['role'],x['direction']) for x in core}):
        rows=[x for x in core if x['role']==role and x['direction']==d]
        coverage.append({'role':role,'direction':d,'rows':len(rows),'digit_sources':sum(digit(x['source']) for x in rows),'question_sources':sum(evidence(x['source'])['has_question'] for x in rows),'source_chars_min':min(len(x['source']) for x in rows),'source_chars_max':max(len(x['source']) for x in rows)})
    groups=collections.defaultdict(list);reject=collections.Counter();ids=set();all_paired=[]
    for split in ('dev','test'):
        my=load(base/split/f'{split}.en-my.tsv');zh=load(base/split/f'{split}.en-zh.tsv')
        m={x['stringID']:x for x in my};z={x['stringID']:x for x in zh}
        assert len(m)==len(my)==len(z)==len(zh) and m.keys()==z.keys()
        for sid,a in m.items():
            b=z[sid];assert sid not in ids;ids.add(sid)
            if a['sourceString']!=b['sourceString'] or url(a['url'])!=url(b['url']) or a['license']!=b['license']:
                reject['PIVOT_METADATA_MISMATCH']+=1;continue
            if a['license'] not in LIC:
                reject['UNCLEAR_ORIGINAL_LICENSE_PUBLIC']+=1;continue
            x=a['targetString'].strip();y=b['targetString'].strip()
            if not norm(x) or not norm(y) or not any('\u1000'<=c<='\u109f' for c in x) or not any('\u4e00'<=c<='\u9fff' for c in y):
                reject['MISSING_OR_SCRIPT']+=1;continue
            u=url(a['url'])
            if not urlsplit(u).netloc:reject['MISSING_SOURCE_URL']+=1;continue
            r={'id':sid,'split':split,'url':u,'license':a['license'],'my':x,'zh':y,'pivot_sha256':text_sha(a['sourceString'].strip()),'document_prefix':sid.split(':')[0]}
            groups[u].append(r);all_paired.append(r)
    # Union URLs by shared document prefix as well; never split original documents.
    roots={u:u for u in groups}
    def find(u):
        while roots[u]!=u:roots[u]=roots[roots[u]];u=roots[u]
        return u
    seen={}
    for u,rs in groups.items():
        for r in rs:
            q=r['document_prefix']
            if q in seen:
                a,b=find(u),find(seen[q]);roots[max(a,b)]=min(a,b)
            else:seen[q]=u
    doc=collections.defaultdict(list)
    for u,rs in groups.items():doc[find(u)].extend(rs)
    # Check all candidate pairs against existing OmniL2L source/reference in both languages.
    # This can group cross-document near duplicates; document pairs share group for isolation.
    # First find exact overlap on all rows, then compare selected representatives below.
    omninorm={lang:{norm(r[col]) for r in omni if r[col].strip()} for lang,col in [('my','burmese'),('zh','chinese')]}
    omnihist={lang:[grams(s) for s in omninorm[lang] if s] for lang in omninorm}
    # Reject any document whose retained representative collides. No cross-role substitution based on outputs.
    docs=[]
    for u,rs in doc.items():
        g='TICO19:'+text_sha(REV+':'+u)[:24]
        docs.append({'group':g,'doc_key':u,'rows':rs})
    docs.sort(key=lambda x:text_sha(SEED+':document:'+x['group']))
    # Preassign document directions before selecting sentence; balance alternating hash-ranked document IDs.
    records=[];excluded=[];used=[]
    for i,x in enumerate(docs):
        direction=('my-zh','zh-my')[i%2];src,tgt=direction.split('-')
        # Source-side explicit digit preference; then deterministic hash. No translated-model output.
        rs=sorted(x['rows'],key=lambda r:(not digit(r[src]),text_sha(SEED+':sentence:'+r['id'])))
        rep=rs[0]
        gs={lang:grams(norm(rep[lang])) for lang in ('my','zh')}
        collision=False
        for lang,g in gs.items():
            for h in omnihist[lang]+[a[lang] for a in used]:
                if 5*min(len(g),len(h))<4*max(len(g),len(h)):continue
                n=len(g&h)
                if 5*n>=4*(len(g)+len(h)-n):collision=True;break
            if collision:break
        if collision:
            excluded.append({'group':x['group'],'id':rep['id'],'reason':'REPRESENTATIVE_NEAR_OR_EXACT_COLLISION'});continue
        used.append(gs)
        records.append({'group':x['group'],'source_id':rep['id'],'split':rep['split'],'direction':direction,'document_urls':sorted({r['url'] for r in x['rows']}),'document_prefixes':sorted({r['document_prefix'] for r in x['rows']}),'source_url':rep['url'],'original_license':rep['license'],'translation_license_declared':'CC0','source_sha256':text_sha(rep[src]),'reference_sha256':text_sha(rep[tgt]),'source_normalized_sha256':text_sha(norm(rep[src])),'reference_normalized_sha256':text_sha(norm(rep[tgt])),'pivot_sha256':rep['pivot_sha256'],'my_sha256':text_sha(rep['my']),'zh_sha256':text_sha(rep['zh']),'source_surface':evidence(rep[src]),'reference_digit':digit(rep[tgt]),'document_candidate_rows':len(x['rows']),'status':'CANDIDATE_ONLY_RETENTION_SUPPLEMENT'})
    # 8 max proposed replacements per direction. Others reserve. Existing Omni roles not modified.
    for d in ('my-zh','zh-my'):
        for i,r in enumerate(x for x in records if x['direction']==d):r['proposed_role']='retention_supplement' if i<8 else 'retention_reserve'
    return {'status':'ACTUAL_DOCUMENT_GROUPED_SUPPLEMENT_NOT_ADMITTED','source':{'repo':'https://huggingface.co/datasets/gmnlp/tico19','revision':REV,'upstream':'https://tico-19.github.io/testset.html','license_note':'Publisher translations CC0; original per-row source licenses retained, unclear public rows excluded. CC BY/SA source attribution and applicable obligations must be honored; no assertion that original license becomes CC0. Pivot English alignment, not direct human zh-my translation or independent gold. Public benchmark pretraining exposure unknown. Eval only.'},'file_hashes':PINS,'omni_core_surface_coverage':coverage,'paired_original_ids':len(ids),'structurally_eligible_pivot_pairs':len(all_paired),'rejected_pair_reasons':dict(reject),'document_groups':len(docs),'representative_candidates':records,'excluded_document_representatives':excluded,'counts_by_role_direction':[{'role':k[0],'direction':k[1],'count':v} for k,v in sorted(collections.Counter((r['proposed_role'],r['direction']) for r in records).items())],'limits':['One representative per original URL/prefix connected group; lexical representative collision check only, not full document cross-history or semantic paraphrase clearance.','No semantic/fact accuracy adjudication, history or protected-custody attestation, actual tokenizer witness or final selection.','Supplement only: independent reviewer may replace at most eight of sixteen core retention rows per direction with independently qualified distinct document groups, before any outputs, retaining required exact quota. Do not change frozen original reservation silently. No training. No medical advice or model outputs.']}
if __name__=='__main__':
 print(json.dumps(build(Path(__file__).resolve().parents[3],Path(sys.argv[1])),ensure_ascii=False,indent=2,sort_keys=True))
