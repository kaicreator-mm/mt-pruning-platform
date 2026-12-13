"""P03 bounded exact-name hints; only consume an already qualified PoiLookup.
Explicit mention spans are supplied by the caller. No fuzzy extraction or data admission.
"""
from dataclasses import dataclass
import json
from poi_lookup import norm

@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    context: dict

def build_hints(source, mentions, lookup, source_lang, target_lang, role, *, max_hints=8, max_bytes=2048):
    if not isinstance(source,str) or not source.strip() or type(max_hints) is not int or not 1<=max_hints<=16 or type(max_bytes) is not int or not 64<=max_bytes<=4096:
        raise ValueError('input or budget')
    if (source_lang,target_lang) not in (('my','zh'),('zh','my')):
        raise ValueError('unsupported translation direction')
    hints=[];decisions=[];last=0;seen=set()
    for m in sorted(mentions,key=lambda m:(m.start,m.end)):
        if type(m.start) is not int or type(m.end) is not int or not last<=m.start<m.end<=len(source):
            raise ValueError('invalid or overlapping mention span')
        last=m.end
        alias=source[m.start:m.end]
        d=lookup.query(alias,source_lang,target_lang,role,m.context)
        record={'start':m.start,'end':m.end,'status':d.status,'reason':d.reason}
        if d.status=='MATCH':
            key=(d.entity_id,norm(alias,source_lang))
            item={'source_name':alias,'target_name':d.target_name}
            if key in seen:
                record['status']='DUPLICATE'
            elif len(hints)>=max_hints or len(json.dumps(hints+[item],ensure_ascii=False,separators=(',',':')).encode())>max_bytes:
                record['status']='BUDGET_OMITTED'
            else:
                hints.append(item);seen.add(key);record['status']='HINT'
        decisions.append(record)
    # Structured data only: a caller must keep source text and hints separate
    # from trusted model instructions when composing the actual model prompt.
    return {'source_text':source,'source_language':source_lang,'target_language':target_lang,
            'name_hints':hints,'decisions':decisions,'scope':'EXACT_QUALIFIED_HINTS_ONLY'}

def exact_target_diagnostics(result, translation):
    """Literal surface presence, not semantic correctness or entity binding."""
    if not isinstance(translation,str):raise ValueError('translation')
    names={h['target_name'] for h in result['name_hints']}
    normalized=norm(translation,result['target_language']) if translation.strip() else ''
    hits=sum(norm(n,result['target_language']) in normalized for n in names)
    return {'distinct_target_surfaces':len(names),'literal_present':hits,
            'literal_missing':len(names)-hits,'semantic_status':'NOT_ESTABLISHED'}
