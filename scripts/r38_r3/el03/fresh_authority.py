"""Bounded fresh read-only GitHub GET fanout; no cache, no POST, no retry."""
from concurrent.futures import ThreadPoolExecutor
import re

MAX_READERS=4
# Exact historical issue identities independently confirmed on live GETs.
FIXED_ISSUES={'7552719856':94,'7554178279':120,'7594104143':95,'7611284674':97,'7613248930':124,'7616252652':126,**{str(k):127 for k in (7616129933,7616484355,7619993664,7621201457,7621240329,7624110983,7624313955,7624394493,7625347004,7625380173,7625497460,7625772911,7626074059,7626387980,7653714983,7653871204,7653944669,7653945824,7654877245,7654913046,7654532188,7654926551)}}
def read_pins(api,sha_text,pins):
    # Every pin gets its own fresh GET, including latest Claim. No substitution
    # with a previous snapshot. Any exception or missing/mismatched identity fails.
    if type(pins) is not dict or not pins or any(not re.fullmatch(r'[1-9][0-9]*',k) or not re.fullmatch(r'[0-9a-f]{64}',h) for k,h in pins.items()):
        raise ValueError('receipt pin schema')
    def read(k):
        x=api('issues/comments/'+k)
        if type(x) is not dict or type(x.get('id')) is not int or str(x['id'])!=k or type(x.get('body')) is not str or sha_text(x['body'])!=pins[k]:
            raise ValueError('receipt drift '+k)
        if not re.fullmatch(r'https://api\.github\.com/repos/kaicreator-mm/mt-pruning-platform/issues/[1-9][0-9]*',x.get('issue_url','')):
            raise ValueError('receipt issue identity '+k)
        if k in FIXED_ISSUES and x['issue_url']!='https://api.github.com/repos/kaicreator-mm/mt-pruning-platform/issues/'+str(FIXED_ISSUES[k]):
            raise ValueError('receipt exact issue drift '+k)
        return x
    with ThreadPoolExecutor(max_workers=MAX_READERS) as pool:
        result=dict(zip(pins,pool.map(read,pins)))
    if set(result)!=set(pins):
        raise ValueError('receipt coverage')
    return result
