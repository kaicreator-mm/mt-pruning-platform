"""Q00 paired generation screen: incomplete decoding cannot count as a gain."""
import math
DIRECTIONS=('my-zh','zh-my')
def compare_pair(base,candidate):
    if base.get('direction') not in DIRECTIONS or base.get('direction')!=candidate.get('direction'):
        raise ValueError('direction mismatch')
    for k in ('token_record_sha256','reference_sha256'):
        if not base.get(k) or base[k]!=candidate.get(k):raise ValueError('unmatched row identity')
    for r in (base,candidate):
        if type(r.get('eos')) is not bool or type(r.get('capped')) is not bool or (r['eos'] and r['capped']):
            raise ValueError('invalid termination flags')
        if type(r.get('generated_tokens')) is not int or r['generated_tokens']<=0:raise ValueError('invalid length')
        if type(r.get('chrfpp')) not in (int,float) or not math.isfinite(r['chrfpp']) or not 0<=r['chrfpp']<=100:
            raise ValueError('invalid chrF++')
    complete=all(r['eos'] and not r['capped'] for r in (base,candidate))
    delta=candidate['chrfpp']-base['chrfpp']
    same=bool(base.get('hypothesis_sha256')) and base['hypothesis_sha256']==candidate.get('hypothesis_sha256')
    if same and base['chrfpp']!=candidate['chrfpp']:raise ValueError('same output inconsistent score')
    return {'direction':base['direction'],'complete_pair':complete,'diagnostic_delta':delta,
            'eligible_delta':delta if complete else None,'same_output':same,
            'status':'HOLD_INCOMPLETE' if not complete else 'COMPLETE_UNCHANGED' if same else 'COMPLETE_CHANGED',
            'promotion_eligible':False}
def compare_panel(base,candidate):
    def index(rows):
        out={}
        for r in rows:
            key=r['token_record_sha256']
            if key in out:raise ValueError('duplicate row')
            out[key]=r
        return out
    a,b=index(base),index(candidate)
    if not a or a.keys()!=b.keys():raise ValueError('panel mismatch')
    pairs=[compare_pair(a[k],b[k]) for k in sorted(a)]
    out={}
    for d in DIRECTIONS:
        p=[r for r in pairs if r['direction']==d]
        if not p:raise ValueError('missing direction')
        ok=[r['eligible_delta'] for r in p if r['complete_pair']]
        out[d]={'pairs':len(p),'complete':len(ok),'incomplete':len(p)-len(ok),
                'diagnostic_mean_delta_complete_pairs':sum(ok)/len(ok) if ok else None,
                'all_complete':len(ok)==len(p)}
    return {'directions':out,'pairs':pairs,'scope':'PAIRED_SCREEN_ONLY_NOT_CORPUS_CHRF_OR_SEMANTIC_REVIEW','promotion_eligible':False}
