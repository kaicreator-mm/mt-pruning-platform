"""Quarantine-only E3 patch preflight; no corpus or training export."""
import hashlib,json,random,unicodedata as U

def require(condition,message):
    if not condition: raise ValueError(message)
def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def strict_json(s):
    def pairs(p):
        d={}
        for k,v in p:
            require(k not in d,'duplicate JSON key');d[k]=v
        return d
    def invalid(x): raise ValueError('invalid JSON constant')
    return json.loads(s,object_pairs_hook=pairs,parse_constant=invalid)
def case_flags(c,senses):
    ids=set(senses); issues=[]
    a=c['expected_action']; sid=c['expected_sense_id']; neg=c['negative_sense_ids']; src=c['source_text']; vis=c['visible_context']; pre=c['source_or_target_prefix']; phase=c['visibility_phase']; q=c['query_span']
    if not isinstance(neg,list) or len(neg)!=len(set(neg)) or not set(neg)<=ids:issues.append('INVALID_NEGATIVE_SET')
    if a not in ('ACCEPT','REJECT','ABSTAIN'):issues.append('INVALID_ACTION')
    if a=='ACCEPT':
        if sid not in ids:issues.append('INVALID_POSITIVE')
        if sid in neg:issues.append('POSITIVE_NEGATIVE_CONFLICT')
        if not isinstance(c['target_text'],str) or not c['target_text'].strip():issues.append('ACCEPT_TARGET_MISSING')
    elif sid is not None:issues.append('NONACCEPT_HAS_POSITIVE')
    if a=='ABSTAIN' and neg:issues.append('ABSTAIN_HAS_NEGATIVE')
    if a=='REJECT' and not neg:issues.append('REJECT_WITHOUT_NEGATIVES')
    if not src.startswith(pre) or vis!=pre or not q or q not in vis:issues.append('VISIBLE_PREFIX_MISMATCH')
    if phase=='full_source_required':
        if pre!=src or vis!=src:issues.append('FULL_SOURCE_MISMATCH')
    elif phase=='prefix_sufficient':
        if not src.startswith(pre) or not any(U.category(x)[0] not in 'PZC' for x in src[len(pre):]):issues.append('NO_MEANINGFUL_SOURCE_SUFFIX')
    elif phase!='insufficient_context':issues.append('UNKNOWN_PHASE')
    return sorted(set(issues))

def scoped_labels(c,senses,scope,version):
    """Labels for explicit local candidates only; not a global-memory judgment."""
    require(isinstance(version,str) and version.strip() and version==digest(senses),'candidate set version mismatch')
    require(not case_flags(c,senses),'case structural failure')
    a=c['expected_action']; neg=set(c['negative_sense_ids']); pos=c['expected_sense_id']; ids=set(senses)
    if a=='REJECT':
        require(scope in ('REJECT_SPECIFIC_CANDIDATES','REJECT_ALL_EXISTING_CANDIDATES'),'missing rejection scope')
        if scope=='REJECT_ALL_EXISTING_CANDIDATES':require(neg==ids,'all candidates not enumerated')
    else:require(scope is None,'unexpected rejection scope')
    return {k:('ACCEPT' if k==pos else 'REJECT' if k in neg else 'UNSUPERVISED') for k in ids}

def project_for_check(c,senses,labels,seed):
    """Only structural diagnostic, never runtime features or persisted training rows.
    No case/sense IDs, label, phase, reason, full source or target in input object.
    Separate label vector, remapped by candidate content when order changes.
    Gloss/equivalents are synthetic candidate descriptions, not real runtime features.
    """
    require(set(labels)==set(senses),'label domain mismatch')
    keys=sorted(senses);random.Random(seed).shuffle(keys)
    features=[{'gloss':senses[k]['gloss'],'target_equivalents':list(senses[k]['target_equivalents'])} for k in keys]
    require(len({digest(f) for f in features})==len(features),'indistinguishable candidate features')
    return {'visible_context':c['visible_context'],'query_span':c['query_span'],'candidates':features},[labels[k] for k in keys]

def apply_atomic(original,patches,senses_by_case):
    """Internal proposed adapter shape: case_id, before_sha256, after (full original case fields).
    V3 external schema must be explicitly reconciled; never infer missing fields.
    Copy-on-success, no mutations and no partial return on any failure.
    """
    out=dict(original); seen=set()
    for p in patches:
        cid=p['case_id'];require(cid in original and cid not in seen,'unknown/duplicate patch case');seen.add(cid)
        before=original[cid];after=p['after'];require(p['before_sha256']==digest(before),'stale base')
        require(set(after)==set(before) and after['case_id']==cid,'incomplete or identity-changing patch')
        require(not case_flags(after,senses_by_case[cid]),'after structural failure')
        out[cid]=after
    return out

def inspect_v2(original,senses_by_case,patches):
    """Project the explicitly supplied v2 field changes, without repairing omissions."""
    seen=set();flags={}; counts={}
    for p in patches:
        cid=p['case_id'];require(cid in original and cid not in seen,'invalid v2 case reference');seen.add(cid);b=original[cid]
        for k in ('visibility_phase','expected_action','expected_sense_id'):
            require(b[k]==p['original_'+k],'stale v2 field')
        for k in ('source_text','visible_context','query_span'):require(b[k]==p[k],'stale v2 text')
        a=dict(b)
        for k in ('visibility_phase','expected_action','expected_sense_id'):a[k]=p['corrected_'+k]
        if p.get('suggested_target_text') is not None:a['target_text']=p['suggested_target_text']
        f=case_flags(a,senses_by_case[cid]); baseline=set(case_flags(b,senses_by_case[cid]));new=sorted(set(f)-baseline)
        if new:flags[cid]=new
        for issue in new:counts[issue]=counts.get(issue,0)+1
    return {'patches':len(seen),'new_structural_flags':counts,'flagged_cases':flags,'status':'QUARANTINE_PREFLIGHT_ONLY','admitted':0}
