"""Bounded fresh read-only GitHub GET fanout; no cache, no POST, no retry."""
from concurrent.futures import ThreadPoolExecutor
import re

MAX_READERS=4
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
        return x
    with ThreadPoolExecutor(max_workers=MAX_READERS) as pool:
        result=dict(zip(pins,pool.map(read,pins)))
    if set(result)!=set(pins):
        raise ValueError('receipt coverage')
    return result
