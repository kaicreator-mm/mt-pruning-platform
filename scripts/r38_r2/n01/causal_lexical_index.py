"""Conservative observed-prefix lexical units, not a linguistic gold segmenter."""
import unicodedata as u
from collections import defaultdict
from engram_index import keys,partitioned_index
FAMILIES=('token_ngram','normalized_lexical','mixed_token2_lexical3')
LAYOUT={2:8192,3:32768}
def script(c):
    if '\u1000'<=c<='\u109f' or '\uaa60'<=c<='\uaa7f' or '\ua9e0'<=c<='\ua9ff':return 'my'
    if '\u3400'<=c<='\u9fff' or '\U00020000'<=c<='\U000323af':return 'zh'
    if u.category(c)[0] in 'LMN' and c!='\ufffd':return 'lex'
    return None
def my_units(run):
    units=[]
    for i,c in enumerate(run):
        onset='\u1000'<=c<='\u102a'
        attaches=(i>0 and run[i-1]=='\u1039') or (i+1<len(run) and run[i+1]=='\u103a')
        if onset and units and not attaches:units.append(c)
        elif units:units[-1]+=c
        else:units.append(c)
    return units
def completed_units(text):
    # Normalization is a key view, not a replacement tokenizer. Never consumes
    # beyond the observed prefix. Defer two trailing Myanmar chunks for possible
    # pending asat/stack attachment; other final lexical chunks also deferred.
    s=u.normalize('NFKC',text).casefold()
    runs=[];cur='';kind=None
    for c in s:
        k=script(c)
        if k is None:
            if cur:runs.append((kind,cur,True));cur='';kind=None
        elif k!=kind:
            if cur:runs.append((kind,cur,True))
            kind=k;cur=c
        else:cur+=c
    if cur:runs.append((kind,cur,False))
    result=[]
    for k,run,closed in runs:
        parts=my_units(run) if k=='my' else list(run) if k=='zh' else [run]
        if not closed:parts=parts[:-(2 if k=='my' else 1)]
        result.extend('L:'+k+':'+x for x in parts if x and '\ufffd' not in x)
    return result
def feature_keys(ids,pos,decode,aliases):
    if not 0<=pos<=len(ids):raise ValueError('position')
    prefix=ids[:pos]
    token=keys(prefix,aliases)
    lex=completed_units(decode(prefix))
    lexical={n:tuple(lex[-n:]) for n in (2,3) if len(lex)>=n}
    return {'token_ngram':token,'normalized_lexical':lexical,'mixed_token2_lexical3':{**({2:token[2]} if 2 in token else {}),**({3:lexical[3]} if 3 in lexical else {})}}
def signature(k,n):
    return tuple(partitioned_index(k,n,h,LAYOUT) for h in (0,1))
def verdict(group_next,own_group=None,ambiguous=False):
    # No semantic target lookup: next-token sets are diagnostic counts used
    # only as predeclared ambiguity proxy, never emitted as predictions.
    other={g:v for g,v in group_next.items() if g!=own_group}
    if len(other)<2:return 'unsupported'
    if ambiguous:return 'hash_ambiguous'
    if len(set().union(*other.values()))!=1:return 'continuation_ambiguous'
    return 'supported_unambiguous_proxy'
