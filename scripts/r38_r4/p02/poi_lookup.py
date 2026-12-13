"""Exact alias retrieval with abstention; caller supplies independently admitted rows.
No automatic source qualification, fuzzy matching, training, or evaluation admission.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib,json,re,unicodedata
LANGS={'my','zh','en'}
CONTEXT=('category','state_region','district','township')
ROLES={'fit','development','independent_test'}

def norm(text,lang=None):
    if not isinstance(text,str) or not text.strip():raise ValueError('nonempty text required')
    n=' '.join(unicodedata.normalize('NFC',text).split())
    return n.casefold() if lang=='en' else n

def digest(row):
    return hashlib.sha256(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

@dataclass(frozen=True)
class Decision:
    status:str
    entity_id:str|None=None
    target_name:str|None=None
    reason:str=''

class PoiLookup:
    def __init__(self,rows,receipts,quarantine=(),*,release_role="fit"):
        """receipts: externally trusted qualification records, not raw candidate flags.
        Quarantine contains unresolved (language,alias) keys; never index their names for output.
        A release builder must populate both from the exact qualified source/role evidence.
        Each runtime index is role-specific; cross-release group isolation is external.
        """
        if release_role not in ROLES:raise ValueError('invalid release role')
        self._release_role=release_role
        self._index=defaultdict(set);self._rows={};groups={}
        self._quarantine=set()
        for lang,alias in quarantine:
            if lang not in LANGS:raise ValueError('unknown quarantine language')
            self._quarantine.add((lang,norm(alias,lang)))
        for row in rows:
            eid=row['entity_id'];group=row['group_id'];role=row['role']
            if not isinstance(eid,str) or not eid.strip() or not isinstance(group,str) or not group.strip() or role not in ROLES:raise ValueError('bad identity or role')
            if role!=release_role:raise ValueError('mixed-role index forbidden')
            if eid in self._rows:raise ValueError('duplicate entity')
            receipt=receipts.get(eid,{})
            if (receipt.get('row_sha256')!=digest(row) or receipt.get('status')!='ACCEPT_EXACT' or receipt.get('role')!=role or receipt.get('group_id')!=group or not isinstance(receipt.get('evidence_id'),str) or not receipt['evidence_id'].strip() or any(receipt.get(k) is not True for k in ('source_verified','rights_verified','trilingual_verified','role_verified'))):
                raise ValueError('unqualified row')
            if groups.setdefault(group,role)!=role:raise ValueError('group leakage')
            names=row['names'];aliases=row.get('aliases',{});ctx=row['context']
            if set(names)!=LANGS or not set(aliases)<=LANGS or set(ctx)!=set(CONTEXT):raise ValueError('incomplete names/context schema')
            normalized={k:(norm(v,'en') if v else None) for k,v in ctx.items()}
            if not normalized['category']:raise ValueError('missing category')
            for lang,value in names.items():norm(value,lang)
            for lang,name in names.items():
                alt=aliases.get(lang,[])
                if not isinstance(alt,list):raise ValueError('bad aliases')
                for text in [name,*alt]:self._index[lang,norm(text,lang)].add(eid)
            self._rows[eid]={'context':normalized,'targets':dict(names)}
    def query(self,alias,source_lang,target_lang,role,context=None):
        if source_lang not in LANGS or target_lang not in LANGS or source_lang==target_lang or role not in ROLES:raise ValueError('invalid query role or languages')
        if role!=self._release_role:return Decision('ABSTAIN',reason='ROLE_NOT_ALLOWED')
        ctx=context if context is not None else {} 
        if not isinstance(ctx,dict) or not set(ctx)<=set(CONTEXT):raise ValueError('unsupported context')
        q={k:norm(v,'en') for k,v in ctx.items()};key=(source_lang,norm(alias,source_lang))
        if key in self._quarantine:return Decision('ABSTAIN',reason='UNRESOLVED_ALIAS')
        ids=self._index.get(key,set());matching=[];unknown=False
        for eid in sorted(ids):
            metadata=self._rows[eid]['context']
            if any(metadata[k] is not None and metadata[k]!=v for k,v in q.items()):continue
            if any(metadata[k] is None for k in q):unknown=True;continue
            matching.append(eid)
        if unknown:return Decision('ABSTAIN',reason='CONTEXT_INCOMPLETE')
        if len(matching)!=1:return Decision('ABSTAIN',reason='AMBIGUOUS' if matching else 'NO_MATCH')
        eid=matching[0]
        return Decision('MATCH',eid,self._rows[eid]['targets'][target_lang])
