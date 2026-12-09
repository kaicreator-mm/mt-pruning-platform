"""PREP-V1 quarantine receipt. Never builds an index or exports training data."""
import argparse, collections as C, json, pathlib as P, re, unicodedata as U
from audit_synthetic_pilot import digest, norm, require, loads, filebytes, language, PIN

LIMITS={'FT':500,'E1':500,'E2':300,'E3':200,'L':100}
SCHEMA='r38-r2-prep-v1'
COMMON=set('schema_version track batch_id record_id lineage_group_id origin role reference_status generator_model self_check quality_flags'.split())
def string(v, label, empty=False):
    require(isinstance(v,str) and (empty or bool(v.strip())) and len(v)<=32768 and all(U.category(c) not in ('Cc','Cs') and c!='\ufffd' for c in v),f'invalid {label}')
    return v
def array(v,label,minimum=0):
    require(isinstance(v,list) and len(v)>=minimum,f'invalid {label}')
    return v
def strings(v,label,minimum=0):
    return [string(x,label) for x in array(v,label,minimum)]
def text(v,lang):
    s=string(v,'language text')
    require(language(s,lang) and norm(s), 'missing expected script')
    return s
def obj(v,fields,label):
    require(isinstance(v,dict) and set(fields.split())<=v.keys(),f'invalid {label}')
    return v
def span(v,s,label):
    v=string(v,label);require(v in s,f'{label} not literal substring')
def identifier(v,label):
    v=string(v,label);require(len(v)<=128 and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]*',v),f'invalid {label}')
    return v
def unique(items,label):
    require(len(set(items))==len(items),f'duplicate {label}')
def pair(v,d,add,target_optional=False):
    obj(v,'source_text target_text','bilingual pair')
    a,b=d.split('-');s=text(v['source_text'],a);add(a,s)
    t=v['target_text']
    if target_optional and t is None:return s,None
    t=text(t,b);add(b,t);return s,t

def check_row(r,track,batch):
    require(isinstance(r,dict) and COMMON<=r.keys(),'missing common fields')
    require(r['schema_version']==SCHEMA and r['track']==track and r['batch_id']==batch,'schema/track/batch mismatch')
    rid=identifier(r['record_id'],'record_id');g=identifier(r['lineage_group_id'],'lineage_group_id')
    require(r['origin']=='gemini_synthetic' and r['role']=='QUARANTINE_CANDIDATE_ONLY' and r['reference_status']=='UNVERIFIED_SYNTHETIC','wrong provenance/role')
    string(r['generator_model'],'model');require(r['self_check'] in ('PASS','UNCERTAIN'),'invalid self_check')
    array(r['quality_flags'],'quality_flags')
    d=r.get('direction'); require(track=='E1' or d in ('zh-my','my-zh'),'invalid direction')
    hashes=set();flags=[];nested=C.Counter()
    def add(lang,s):hashes.add((lang,digest(norm(s).encode())))
    if track=='FT':
        obj(r,'category length_bucket semantic_invariants ambiguity_note','FT')
        string(r['category'],'category');require(r['length_bucket'] in ('short','medium','long'),'invalid length')
        strings(r['semantic_invariants'],'invariants');string(r['ambiguity_note'],'ambiguity',True);pair(r,d,add)
    elif track=='E1':
        obj(r,'doc_id lang text domain register candidate_spans','E1')
        identifier(r['doc_id'],'doc_id');require(r['lang']=='my','wrong mono language')
        s=text(r['text'],'my');add('my',s);string(r['domain'],'domain');string(r['register'],'register')
        # The taskbook did not prescribe inner span field names. Review rather than silently guess.
        for v in array(r['candidate_spans'],'spans'):
            if not isinstance(v,dict) or not isinstance(v.get('span',v.get('text')),str):
                flags.append('E1_SPAN_SCHEMA_REVIEW');continue
            span(v.get('span',v.get('text')),s,'mono span');nested['spans']+=1
    elif track=='E2':
        obj(r,'source_lexeme sense_id sense_gloss target_equivalents examples confusable_senses register domain','E2')
        text(r['source_lexeme'],d.split('-')[0]);identifier(r['sense_id'],'sense_id');string(r['sense_gloss'],'gloss')
        for t in strings(r['target_equivalents'],'equivalents',1):text(t,d.split('-')[1])
        array(r['confusable_senses'],'confusable_senses');string(r['register'],'register');string(r['domain'],'domain')
        ids=[];seen=set()
        for v in array(r['examples'],'examples',3):
            obj(v,'example_id source_span target_span semantic_invariants','example')
            ids.append(identifier(v['example_id'],'example_id'));s,t=pair(v,d,add)
            span(v['source_span'],s,'source span');span(v['target_span'],t,'target span');strings(v['semantic_invariants'],'invariants')
            if norm(s) in seen:flags.append('REPEATED_EXAMPLE_SOURCE')
            seen.add(norm(s));nested['examples']+=1
        unique(ids,'example_id')
    elif track=='E3':
        obj(r,'surface_form senses cases','E3');text(r['surface_form'],d.split('-')[0])
        senses={}
        for v in array(r['senses'],'senses',2):
            obj(v,'sense_id gloss target_equivalents','sense');sid=identifier(v['sense_id'],'sense_id')
            require(sid not in senses,'duplicate sense');string(v['gloss'],'gloss')
            for t in strings(v['target_equivalents'],'equivalents',1):text(t,d.split('-')[1])
            senses[sid]=v
        ids=[];accept=set();actions=set();neg_count=0
        for v in array(r['cases'],'cases',3):
            obj(v,'case_id source_text target_text query_span visible_context visibility_phase source_or_target_prefix expected_sense_id expected_action negative_sense_ids reason','case')
            ids.append(identifier(v['case_id'],'case_id'));s,t=pair(v,d,add,True)
            action=v['expected_action'];require(action in ('ACCEPT','REJECT','ABSTAIN'),'invalid action');actions.add(action)
            sid=v['expected_sense_id'];require(sid is None or sid in senses,'unknown expected sense')
            neg=strings(v['negative_sense_ids'],'negative senses');unique(neg,'negative sense')
            require(all(x in senses and x!=sid for x in neg),'bad negative sense')
            neg_count+=len(neg)
            if action=='ACCEPT':
                require(sid is not None and t is not None,'ACCEPT missing positive sense/translation');accept.add(sid)
            if action=='ABSTAIN':require(sid is None,'ABSTAIN has forced sense')
            string(v['reason'],'reason')
            phase=string(v['visibility_phase'],'phase').upper().replace('-','_').replace(' ','_')
            prefix=v['source_or_target_prefix'];query=string(v['query_span'],'query span',True)
            # Never infer the model's actual visible tokens from synthetic references.
            # Unknown/underspecified phases are review flags, not positive causal evidence.
            if not isinstance(prefix,str) or not isinstance(v['visible_context'],str):
                flags.append('E3_VISIBILITY_SCHEMA_REVIEW')
            elif phase in ('SOURCE_PREFIX','SOURCE_COMPLETE','TARGET_PREFIX'):
                string(prefix,'prefix',True);vis=string(v['visible_context'],'visible context',True)
                if phase=='SOURCE_COMPLETE':
                    if prefix!=s or vis!=s or (query and query not in s):flags.append('E3_SOURCE_COMPLETE_MISMATCH')
                elif phase=='SOURCE_PREFIX':
                    if not s.startswith(prefix) or vis not in (prefix,'') or (query and query not in prefix):flags.append('E3_SOURCE_PREFIX_LEAK_RISK')
                else:
                    if t is None or not t.startswith(prefix) or vis not in (prefix,s+prefix,s,'') or (query and query not in prefix and query not in s):flags.append('E3_TARGET_PREFIX_LEAK_RISK')
                    # Even a structurally valid synthetic target prefix is NOT a real generated prefix.
                    flags.append('E3_SYNTHETIC_TARGET_PREFIX_ONLY')
            else:flags.append('E3_VISIBILITY_PHASE_REVIEW')
            nested['cases']+=1
        unique(ids,'case_id');require(len(accept)>=2 and 'ABSTAIN' in actions and neg_count>=1,'incomplete contrast/negative/abstain coverage')
    elif track=='L':
        obj(r,'category contrast_type variants changed_factors dependency_notes','L')
        require(r['contrast_type'] in ('single','compound'),'invalid contrast')
        factors=strings(r['changed_factors'],'changed factors',1)
        if r['contrast_type']=='single':require(len(factors)==1,'single contrast has multiple factors')
        ids=[];seen=set()
        for v in array(r['variants'],'variants',2):
            obj(v,'variant_id semantic_invariants','variant');ids.append(identifier(v['variant_id'],'variant_id'))
            s,t=pair(v,d,add);strings(v['semantic_invariants'],'invariants')
            if norm(s) in seen:flags.append('REPEATED_VARIANT_SOURCE')
            seen.add(norm(s));nested['variants']+=1
        unique(ids,'variant_id')
    else:raise ValueError('unknown track')
    return rid,g,hashes,flags,nested

def audit(folders,contract):
    raw=filebytes(contract,8<<20);require(digest(raw)==PIN,'metadata pin mismatch')
    old=loads(raw.decode('utf-8'))['rows'];require(len(old)==254,'metadata row count')
    historical={r[k] for r in old for k in ('source_normalized_sha256','reference_normalized_sha256','target_normalized_sha256') if r.get(k)}
    seen=set();batches=set();owners=C.defaultdict(set);links=C.defaultdict(set);history=set();reports=[]
    for folder in folders:
        raw=filebytes(folder/'manifest.json',1<<20);m=loads(raw.decode('utf-8'))
        obj(m,'batch_id track actual_records actual_groups files uncertain_count completion_status','manifest')
        track=m['track'];batch=m['batch_id'];require(track in LIMITS and isinstance(batch,str) and re.fullmatch(track+r'-[0-9]{3}',batch),'bad batch')
        require(batch not in batches,'duplicate batch');batches.add(batch)
        count=0;uncertain=0;groups=set();local_owner={};directions=C.Counter();categories=C.Counter();flags={};nested=C.Counter();digests={}
        for f in array(m['files'],'files',1):
            obj(f,'name rows','file');name=f['name'];require(isinstance(name,str) and re.fullmatch(r'[A-Za-z0-9_.-]+\.jsonl',name) and name not in digests,'bad/duplicate file name')
            b=filebytes(folder/name,8<<20);h=digest(b);digests[name]=h
            if f.get('sha256') is not None:require(f['sha256']==h,'file hash mismatch')
            lines=b.decode('utf-8').splitlines();require(len(lines)==f['rows'],'file rows mismatch')
            for line in lines:
                r=loads(line);rid,g,hashes,issues,n=check_row(r,track,batch)
                require(rid not in seen,'duplicate global record ID');seen.add(rid)
                require(local_owner.setdefault(g,name)==name,'lineage split across files in batch')
                count+=1;groups.add(g);uncertain+=r['self_check']=='UNCERTAIN';directions[r.get('direction','my')]+=1;categories[r.get('category',r.get('domain','UNSPECIFIED'))]+=1;nested.update(n)
                if issues:flags[rid]=sorted(set(issues))
                links[g].add(batch)
                for k in hashes:
                    owners[k].add(g)
                    if k[1] in historical:history.add(g)
        require(0<count<=LIMITS[track] and count==m['actual_records'] and len(groups)==m['actual_groups'] and uncertain==m['uncertain_count'],'batch counts mismatch')
        reports.append(dict(batch=batch,track=track,records=count,groups=len(groups),uncertain=uncertain,manifest_sha256=digest(raw),file_sha256=digests,direction_counts=dict(directions),category_counts=dict(categories),nested_counts=dict(nested),visibility_and_structure_flags=flags,planned_records=LIMITS[track],shortfall=LIMITS[track]-count,completion_status=m['completion_status']))
    # Same complete source/target text across directions and tracks, using language-oriented hashes.
    # Same lineage is not independent. Distinct lineages sharing a text are flagged, not auto-merged.
    overlaps=sorted({tuple(sorted(v)) for v in owners.values() if len(v)>1})
    return dict(status='QUARANTINE_STRUCTURE_REVIEW_REQUIRED',batches=reports,total_records=len(seen),distinct_lineages=len(links),shared_lineages={k:sorted(v) for k,v in sorted(links.items()) if len(v)>1},cross_lineage_exact_or_reverse=overlaps,historical_metadata_exact_hits=sorted(history),new_admitted_groups=0,new_model_requests=0,new_updates=0,limits='No real tokenizer/index or role admission. Only full-text normalized hash comparisons across supplied batches and 254 pinned historical metadata rows; near/semantic/history/rights checks remain. Visibility flags are not causal execution evidence. Synthetic prefixes never actual decoder prefixes.')
def main():
    p=argparse.ArgumentParser();p.add_argument('--contract',type=P.Path,required=True);p.add_argument('--output',type=P.Path,required=True);p.add_argument('folders',type=P.Path,nargs='+');a=p.parse_args()
    r=audit(a.folders,a.contract)
    with a.output.open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2);f.write('\n')
if __name__=='__main__':main()
