"""Prospective power design, synthetic tests only. Actual independent data not accessed."""
import importlib.util,pathlib,math,statistics,json,sys,numpy as np
P=pathlib.Path
sp=importlib.util.spec_from_file_location("stats",P(__file__).with_name("statistical-ranking.py"));s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
def need(x,m):
 if not x:raise ValueError(m)
ALPHA=.05/6;POWER=.8;MARGIN=1.;Z=statistics.NormalDist().inv_cdf(1-ALPHA)
def influence(teacher,candidate):
 n=len(teacher);need(n==len(candidate)==32,"32 paired calibration groups")
 def delta(ii):return s.score(s.sumstats(candidate,ii))-s.score(s.sumstats(teacher,ii))
 point=delta(range(n));return [n*point-(n-1)*delta([j for j in range(n) if j!=i]) for i in range(n)]
def wilson_lower(p,n):
 z=statistics.NormalDist().inv_cdf(.95);a=z*z/n
 return (p+a/2-z*math.sqrt(p*(1-p)/n+a/(4*n)))/(1+a)
def design(influences,available,replicates=4000):
 need(set(influences)==set(s.DIRS) and all(len(x)==32 and all(math.isfinite(v) for v in x) for x in influences.values()),"influence inventory")
 need(type(available) is int and available>=0 and type(replicates) is int and 1000<=replicates<=4000,"design budget")
 std={d:statistics.stdev(v) for d,v in influences.items()}
 # Under planning alternative true delta=0, fixed margin 1; normal approximation plus empirical simulation.
 zbeta=statistics.NormalDist().inv_cdf(POWER)
 n=max(120,math.ceil(max((Z+zbeta)**2*v*v/MARGIN**2 for v in std.values())))
 results=[];cap=min(available,5000)
 while n<=cap:
  # Same simulated aligned group draws for every direction.
  rng=np.random.default_rng(270030);counts={d:0 for d in s.DIRS}
  x={d:np.asarray(v,dtype=np.float64)-np.mean(v) for d,v in influences.items()}
  for start in range(0,replicates,128):
   size=min(128,replicates-start);idx=rng.integers(0,32,size=(size,n))
   for d,v in x.items():
    a=v[idx];lower=a.mean(1)-Z*a.std(1,ddof=1)/math.sqrt(n)
    counts[d]+=int(np.sum(lower>=-MARGIN))
  lower={d:wilson_lower(k/replicates,replicates) for d,k in counts.items()}
  results.append(dict(groups=n,power={d:k/replicates for d,k in counts.items()},mc_lower95=lower))
  if min(lower.values())>=POWER:
   return dict(status="PROPOSED_POWER_DESIGN_REQUIRES_REVIEW",groups=n,attempts=results,sd=std,alpha=ALPHA,replicates=replicates,limits="Centered calibration jackknife influence resampling; normal lower-bound approximation, Monte Carlo uncertainty only, not final bootstrap/noninferiority or assurance of true external distribution. Independent review and actual disjoint inventory required.")
  n=max(n+1,math.ceil(n*1.25))
 return dict(status="BLOCKED_INSUFFICIENT_DATA_OR_BUDGET",attempts=results,sd=std,minimum_next=n,available=available)
def selftest():
 x={d:[(-1)**i*.2 for i in range(32)] for d in s.DIRS};a=design(x,120,1000);assert a["groups"]==120
 x={d:[(-1)**i*100 for i in range(32)] for d in s.DIRS};assert design(x,120,1000)["status"].startswith("BLOCKED")
 v=[[10,10,10]*8 for i in range(32)];assert influence(v,v)==[0.]*32
 print("PASS synthetic paired influence and power design; actual fresh-data power/inventory NOT_RUN")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
