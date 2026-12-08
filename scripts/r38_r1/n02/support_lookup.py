"""Fit-only support policy. Uses exact N01 key and partitioned hash functions."""
import collections,hashlib,json,sys
from pathlib import Path
try:
    from engram_index import keys,partitioned_index,decimal_alias
except ModuleNotFoundError:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'n01'))
    from engram_index import keys,partitioned_index,decimal_alias
LAYOUT={2:8192,3:32768}
def signature(n,k):
    return tuple(partitioned_index(k,n,h,LAYOUT) for h in range(2))
class Support:
    def __init__(self,groups,aliases):
        self.aliases=dict(aliases)
        self.groups={2:collections.defaultdict(set),3:collections.defaultdict(set)}
        self.buckets={2:collections.defaultdict(set),3:collections.defaultdict(set)}
        for group,ids in groups:
            # At position p hidden contains current token; key ends there.
            # Last token has no next-token objective, exclude as in N01 census.
            for p in range(1,len(ids)):
                for n,k in keys(ids[max(0,p-3):p],self.aliases).items():
                    self.groups[n][k].add(group)
                    self.buckets[n][signature(n,k)].add(k)
    def at(self,prefix,exclude_group=None):
        kk=keys(prefix,self.aliases);idx=[0,8192,16384,49152];mask=[False]*4;why=[]
        for n in (2,3):
            j=(n-2)*2
            if n not in kk:why.append('short');continue
            k=kk[n];sig=signature(n,k);idx[j:j+2]=sig
            groups=self.groups[n].get(k,set())-{exclude_group}
            # Require two distinct fit groups in training excluding current
            # group, and reject unseen or full-signature ambiguous keys.
            if len(groups)<2:why.append('unsupported');continue
            if self.buckets[n].get(sig,set())!={k}:why.append('ambiguous');continue
            mask[j:j+2]=[True,True];why.append('accepted')
        return idx,mask,why
    def sequence(self,ids,exclude_group=None):
        # Hidden p sees input through p, never target token p+1.
        return [self.at(ids[max(0,p-2):p+1],exclude_group) for p in range(len(ids))]
    def stats(self):
        return {str(n):{'keys':len(self.groups[n]),'supported_keys':sum(len(g)>=2 for g in self.groups[n].values()),'ambiguous_signatures':sum(len(k)>1 for k in self.buckets[n].values())} for n in (2,3)}
