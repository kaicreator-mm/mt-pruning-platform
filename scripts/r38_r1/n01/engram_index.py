"""Deterministic internal Engram key reference, not an external bilingual retriever."""
from collections import Counter,defaultdict
import hashlib,json,unicodedata
ORDERS=(2,3)
HEADS=2
NAMESPACE=b'HyMT3-R38-R1-Engram-Lite-v1'
def decimal_alias(piece):
    # Only a complete decimal token, with unchanged surrounding whitespace.
    # No splitting, joining, replacing base IDs, or normalization of script text.
    s=piece.strip()
    if not s or not all(c.isdecimal() for c in s):return None
    l=len(piece)-len(piece.lstrip());r=len(piece)-len(piece.rstrip())
    return 'D:'+piece[:l]+''.join(str(unicodedata.decimal(c)) for c in s)+(piece[len(piece)-r:] if r else '')
def canonical_id(i,aliases):
    if not isinstance(i,int) or i<0:raise ValueError('invalid token ID')
    return aliases.get(i,'T:'+str(i))
def keys(prefix,aliases):
    return {n:tuple(canonical_id(i,aliases) for i in prefix[-n:]) for n in ORDERS if len(prefix)>=n}
def index(key,n,head,rows):
    if n not in ORDERS or len(key)!=n or not 0<=head<HEADS or rows<=0:raise ValueError('invalid key layout')
    data=json.dumps([n,head,key],ensure_ascii=False,separators=(',',':')).encode()
    h=hashlib.blake2b(data,digest_size=8,person=b'R38Engram-v1').digest()
    return (ORDERS.index(n)*HEADS+head)*rows+int.from_bytes(h,'little')%rows
def causal_indices(prefix,aliases,rows):
    return [index(k,n,h,rows) for n,k in keys(prefix,aliases).items() for h in range(HEADS)]
def collision_summary(group_support,rows):
    out={}
    for n in ORDERS:
        eligible={k for k,g in group_support[n].items() if len(g)>=2}
        heads=[]
        for h in range(HEADS):
            all_buckets=defaultdict(set)
            for k in group_support[n]:all_buckets[index(k,n,h,rows)].add(k)
            support_buckets=defaultdict(set)
            for k in eligible:support_buckets[index(k,n,h,rows)].add(k)
            all_colliding=sum(len(v) for v in all_buckets.values() if len(v)>1)
            supported_colliding=sum(len(v) for v in support_buckets.values() if len(v)>1)
            # Also count recurring keys sharing a row with any singleton key.
            supported_contaminated=sum(k in eligible for v in all_buckets.values() if len(v)>1 for k in v)
            heads.append(dict(head=h,active_rows=len(all_buckets),all_distinct=len(group_support[n]),all_colliding_keys=all_colliding,recurring_distinct=len(eligible),recurring_collision_keys=supported_colliding,recurring_rows_contaminated_keys=supported_contaminated,recurring_collision_fraction=supported_colliding/max(1,len(eligible)),recurring_contaminated_fraction=supported_contaminated/max(1,len(eligible))))
        out[str(n)]=heads
    return out

def partitioned_index(key,n,head,layout):
    # One contiguous table with disjoint order/head ranges; no variable runtime size.
    rows=layout[n]
    offset=sum(layout[o]*HEADS for o in ORDERS if o<n)
    return offset+head*rows+index(key,n,head,rows)%rows

def partitioned_summary(support,layout):
    out={}
    for n in ORDERS:
        keys0=support[n]; recurring={k for k,g in keys0.items() if len(g)>=2}
        sig=defaultdict(set);marginal=[defaultdict(set) for _ in range(HEADS)]
        for k in keys0:
            ix=tuple(partitioned_index(k,n,h,layout) for h in range(HEADS))
            sig[ix].add(k)
            for h,i in enumerate(ix):marginal[h][i].add(k)
        out[str(n)]={'all_keys':len(keys0),'recurring_keys':len(recurring),'joint_collision_keys':sum(len(v) for v in sig.values() if len(v)>1),'joint_recurring_contaminated':sum(k in recurring for v in sig.values() if len(v)>1 for k in v),'heads':[]}
        for h,b in enumerate(marginal):
            both=sum(len(v&recurring) for v in b.values() if len(v&recurring)>1)
            contaminated=sum(len(v&recurring) for v in b.values() if len(v)>1)
            out[str(n)]['heads'].append({'head':h,'active_rows':len(b),'recurring_collision_keys':both,'recurring_collision_fraction':both/max(1,len(recurring)),'recurring_contaminated_keys':contaminated,'recurring_contaminated_fraction':contaminated/max(1,len(recurring))})
    return out
