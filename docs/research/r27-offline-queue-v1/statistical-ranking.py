"""Prospective paired chrF++ sufficient-statistics evaluation and ranking.
No real data access. Input statistics must originate in pinned sacrebleu 2.6.0.
"""
import math,random,hashlib,json,sys
DIRS=("zh-my","my-zh","zh-en","en-zh","en-my","my-en")
SIGNATURE="nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0"
def need(v,m):
 if not v:raise ValueError(m)
def score(stats):
 # SacreBLEU effective-order corpus chrF, beta=2, 6 char + 2 word orders.
 need(len(stats)==24 and all(type(v) is int and v>=0 for v in stats),"statistics")
 p=r=0.;orders=0
 for h,ref,match in zip(stats[::3],stats[1::3],stats[2::3]):
  need(match<=min(h,ref),"match count")
  if h and ref:p+=match/h;r+=match/ref;orders+=1
 if not orders:return 0.
 p/=orders;r/=orders
 return 500*p*r/(4*p+r) if p+r else 0.
def sumstats(rows,indices):
 out=[0]*24
 for i in indices:
  for j,x in enumerate(rows[i]):out[j]+=x
 return out
def quantile(a,p):
 a=sorted(a);i=(len(a)-1)*p;k=int(i);return a[k]+(a[min(k+1,len(a)-1)]-a[k])*(i-k)
def _evaluate(panel,models,*,replicates=10000,seed=270029):
 need(panel["signature"]==SIGNATURE,"metric signature")
 groups=panel["groups"];n=len(groups)
 need(n in (16,32) and len(set(groups))==n and all(type(g) is str for g in groups),"panel size")
 need("teacher" in models and 2<=len(models)<=4,"models")
 for name,ds in models.items():
  need(set(ds)==set(DIRS),"direction inventory")
  for d in DIRS:
   need(set(ds[d])==set(groups),"group inventory")
   for v in ds[d].values():score(v)
 # Sort by frozen order, same paired sample for all directions and all models.
 a={name:{d:[ds[d][g] for g in groups] for d in DIRS} for name,ds in models.items()}
 point={m:{d:score(sumstats(a[m][d],range(n)))-score(sumstats(a["teacher"][d],range(n))) for d in DIRS} for m in models if m!="teacher"}
 samples={m:{d:[] for d in DIRS} for m in point};rng=random.Random(seed)
 need(type(replicates) is int and 1<=replicates<=10000,"bootstrap budget")
 index_hash=hashlib.sha256()
 for _ in range(replicates):
  ii=[rng.randrange(n) for _ in range(n)];index_hash.update(bytes(ii))
  for d in DIRS:
   base=score(sumstats(a["teacher"][d],ii))
   for m in point:samples[m][d].append(score(sumstats(a[m][d],ii))-base)
 return dict(signature=SIGNATURE,groups=n,replicates=replicates,seed=seed,index_sha256=index_hash.hexdigest(),models={m:dict(delta=point[m],ci95={d:[quantile(v,.025),quantile(v,.975)] for d,v in ds.items()},one_sided_bonferroni_lower={d:quantile(v,.05/6) for d,v in ds.items()},research_numeric_pass=all(v>=-1 for v in point[m].values())) for m,ds in samples.items()},limits="Research intervals only, not formal noninferiority. Linear empirical quantile, shared aligned-group resampling. Actual pinned scorer parity and independent review required.")
def evaluate(panel,models,*,replicates=10000,seed=270029):
 need(replicates==10000 and seed==270029,"frozen production bootstrap")
 return _evaluate(panel,models,replicates=replicates,seed=seed)
def rank(candidates):
 """All candidates fixed before scoring. Only hard+six-direction pass may advance."""
 need(1<=len(candidates)<=3,"candidate budget")
 seen=set()
 for c in candidates:
  d=c["delta"];h=c["mask_sha256"]
  need(len(h)==64 and all(x in "0123456789abcdef" for x in h) and h not in seen,"distinct mask identity");seen.add(h)
  need(set(d)==set(DIRS) and all(math.isfinite(x) for x in d.values()),"score coverage")
  need(type(c["hard_pass"]) is bool and type(c["bytes"]) is int and c["bytes"]>0 and c["mechanism_accepted"] is True,"eligibility")
 def key(c):
  d=c["delta"];return (not c["hard_pass"],sum(v<-1 for v in d.values()),-min(d.values()),-min(d["zh-my"],d["my-zh"]),-math.fsum(d.values())/6,c["bytes"],c["mask_sha256"])
 ordered=sorted(candidates,key=key);best=ordered[0];ok=best["hard_pass"] and min(best["delta"].values())>=-1
 return dict(ranked=[c["mask_sha256"] for c in ordered],freeze_candidate=best["mask_sha256"] if ok else None,status="PROPOSED_FREEZE_REQUIRES_REVIEW" if ok else "STOP_NO_PASS",no_reselection=True)
def selftest():
 perfect=[10,10,10]*8;half=[10,10,5]*8;zero=[0,0,0]*8
 assert score(perfect)==100 and score(half)==50 and score(zero)==0
 assert abs(score([10,5,5]*8)-500*.5/(2+1))<1e-12
 g=[str(i) for i in range(16)];p=dict(signature=SIGNATURE,groups=g)
 a={d:{i:perfect for i in g} for d in DIRS};b={d:{i:half for i in g} for d in DIRS}
 r=_evaluate(p,{"teacher":a,"candidate":b},replicates=100);assert r["models"]["candidate"]["delta"]==dict.fromkeys(DIRS,-50.)
 assert r["models"]["candidate"]["ci95"]["zh-my"]==[-50.,-50.]
 def cand(h,v,hard=True):return dict(mask_sha256=h*64,delta=dict.fromkeys(DIRS,v),hard_pass=hard,bytes=1,mechanism_accepted=True)
 x=[cand("a",0,False),cand("b",-.5),cand("c",-2)]
 assert rank(x)["freeze_candidate"]=="b"*64 and rank(x[::-1])==rank(x)
 assert rank([cand("c",-2)])["freeze_candidate"] is None
 for fn in (lambda:score([1,1,2]*8),lambda:_evaluate(p,{"teacher":a,"candidate":{}},replicates=1),lambda:evaluate(p,{"teacher":a,"candidate":b},replicates=1,seed=1),lambda:rank([cand("a",0),cand("a",0)])):
  try:fn()
  except ValueError:pass
  else:raise AssertionError("negative accepted")
 print("PASS synthetic chrF sufficient-statistics, paired group bootstrap, fixed candidate ranking and 3 negatives; pinned scorer parity NOT_RUN")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
