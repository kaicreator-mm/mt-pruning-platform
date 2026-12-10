"""L02 CPU scoring preparation, using L01's exact two package versions.

Run in an isolated metric environment. Inputs are private, already reconciled
prediction/reference rows; caller owns checkpoint and receipt authentication.
No candidate selection or semantic qualification is performed here.
"""
import math
from collections import Counter


def metric():
    import numpy
    import sacrebleu
    if numpy.__version__ != '2.2.6' or sacrebleu.__version__ != '2.6.0':
        raise ValueError('L01 metric environment version mismatch')
    return sacrebleu


def sentence_score(hyp, ref):
    return metric().sentence_chrf(hyp,[ref],word_order=2).score


def paired_summary(rows, *, role, control, candidate, expected_groups):
    if role not in ('calibration','selection') or control==candidate:
        raise ValueError('role or arm')
    groups=dict(expected_groups)
    if not groups or set(groups.values())!={'zh-my','my-zh'}:
        raise ValueError('bidirectional expected groups required')
    counts=Counter(groups.values())
    if counts['zh-my']!=counts['my-zh']:
        raise ValueError('unbalanced expected panel')
    by={}
    for row in rows:
        if set(row)!={'arm','group','role','direction','prediction','reference'}:
            raise ValueError('row schema')
        key=(row['arm'],row['group'])
        if row['role']!=role or row['arm'] not in (control,candidate) or row['group'] not in groups or row['direction']!=groups[row['group']] or key in by:
            raise ValueError('unexpected or duplicate pair')
        if not isinstance(row['prediction'],str) or not isinstance(row['reference'],str) or not row['reference'].strip():
            raise ValueError('text contract')
        by[key]=row
    if set(by)!={(a,g) for a in (control,candidate) for g in groups}:
        raise ValueError('incomplete paired panel')
    sb=metric();out={}
    for d in ('zh-my','my-zh'):
        ids=sorted(g for g,v in groups.items() if v==d)
        refs=[];base=[];cand=[]
        for g in ids:
            a,b=by[control,g],by[candidate,g]
            if a['reference']!=b['reference']:
                raise ValueError('reference drift')
            refs.append(a['reference']);base.append(a['prediction']);cand.append(b['prediction'])
        corpus=[sb.corpus_chrf(h,[refs],word_order=2).score for h in (base,cand)]
        sent=[[sb.sentence_chrf(h,[r],word_order=2).score for h,r in zip(hyps,refs)] for hyps in (base,cand)]
        diffs=[b-a for a,b in zip(*sent)]
        if not all(math.isfinite(x) and 0<=x<=100 for x in corpus+sent[0]+sent[1]):
            raise ValueError('invalid score')
        out[d]={'groups':len(ids),'control_corpus_chrf2pp':corpus[0],
                'candidate_corpus_chrf2pp':corpus[1],'delta_corpus_chrf2pp':corpus[1]-corpus[0],
                'control_mean_sentence_chrf2pp':sum(sent[0])/len(ids),
                'candidate_mean_sentence_chrf2pp':sum(sent[1])/len(ids),
                'wins':sum(x>1e-9 for x in diffs),'ties':sum(abs(x)<=1e-9 for x in diffs),'losses':sum(x< -1e-9 for x in diffs)}
    return {'status':'MATCHED_METRIC_ONLY_SEMANTIC_REVIEW_REQUIRED','role':role,
            'control':control,'candidate':candidate,'metric':'chrF++','sacrebleu':'2.6.0','numpy':'2.2.6',
            'directions':out}
