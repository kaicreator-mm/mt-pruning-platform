"""Partition exact scored target tokens at verified decoded text boundaries.

Tokens crossing an edit boundary are included in the local window. No
retokenization of archived paths; a window may include neighboring text.
"""
import math


def partition(ids, logprobs, text, edit_start, edit_end, decode, prefix_len, eos=120025):
    if not (0 <= edit_start < edit_end <= len(text)):
        raise ValueError('edit bounds')
    if not ids or ids[-1] != eos or eos in ids[:-1] or len(ids)-prefix_len != len(logprobs):
        raise ValueError('path alignment')
    if not all(math.isfinite(x) and x <= 1e-9 for x in logprobs):
        raise ValueError('invalid log probability')
    if not 0 <= prefix_len < len(ids)-1 or decode(ids[:-1]) != text:
        raise ValueError('text roundtrip')
    # Decode prefixes from exact raw IDs, not independently encoded substrings.
    valid=[]
    for n in range(prefix_len,len(ids)):
        p=decode(ids[:n])
        if '\ufffd' not in p and text.startswith(p):
            valid.append((n,len(p)))
    if not valid or valid[0][0]!=prefix_len or valid[-1]!=(len(ids)-1,len(text)):
        raise ValueError('missing verified boundary')
    if any(b[1]<a[1] for a,b in zip(valid,valid[1:])):
        raise ValueError('non-monotone decoded boundaries')
    before=[(n,c) for n,c in valid if c<=edit_start]
    after=[(n,c) for n,c in valid if c>=edit_end]
    if not before or not after:raise ValueError('edit outside scored path')
    lo,lc=before[-1];hi,hc=after[0]
    if not lo<hi:raise ValueError('empty window')
    a,b=lo-prefix_len,hi-prefix_len
    parts={'lead':math.fsum(logprobs[:a]),'local_window':math.fsum(logprobs[a:b]),'suffix':math.fsum(logprobs[b:-1]),'eos':logprobs[-1]}
    if not math.isclose(math.fsum(parts.values()),math.fsum(logprobs),rel_tol=1e-12,abs_tol=1e-9):raise ValueError('conservation')
    return {'parts':parts,'window_tokens':hi-lo,'window_token_range':[lo,hi],'window_char_range':[lc,hc],'boundary_overhang_chars':[edit_start-lc,hc-edit_end],'window_text':text[lc:hc],'exact_boundaries':lc==edit_start and hc==edit_end}


def interaction(context, paraphrase):
    """Both source variants must score identical target windows per path."""
    for label in ('correct','contrast'):
        a,b=context[label],paraphrase[label]
        for k in ('window_tokens','window_token_range','window_char_range','window_text','boundary_overhang_chars'):
            if a[k]!=b[k]:raise ValueError('target window changed across sources')
    def delta(x):return {k:x['correct']['parts'][k]-x['contrast']['parts'][k] for k in x['correct']['parts']}
    a,b=delta(context),delta(paraphrase)
    return {'context':a,'paraphrase':b,'source_interaction':{k:b[k]-a[k] for k in a}}
