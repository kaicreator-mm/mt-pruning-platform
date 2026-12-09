"""Full batch/index coverage and off proof; no extra model arm."""
from repair_arm_runtime import expected_batches
def coverage(lines,panel,trained):
 from collections import Counter
 want=expected_batches(panel,trained);batches=set();pending=[];indices=0
 for line in lines:
  if line.startswith('R38_BRIDGE_BATCH '):
   assert not pending
   _,i,s,p,n=line.split();k=(int(i),s,int(p),int(n))
   assert k in want and k not in batches
   batches.add(k);pending=list(range(k[2],k[2]+k[3]))
  elif line.startswith('R38_BRIDGE_INDEX '):
   _,pos,*idx=line.split();assert len(idx)==4 and pending and pending.pop(0)==int(pos)
   indices+=1
 assert not pending and batches==want
 assert indices==sum(k[3] for k in want)==(4665 if trained else 2617)
 return {'batches':len(batches),'indices':indices}
def off_route(original,off):
 # Exact executed group descriptors, including all captures/replays and stream assignments.
 # An absent log or empty trace is not evidence. Active controls separately require lookup.
 assert original and set(original)==set(off) and all(original[k]==off[k] for k in original)
 return True

def lookup_coverage(lines,panel,trained,causal=False,reject=False):
 from collections import Counter
 want=Counter((p,n) for _,s,p,n in expected_batches(panel,trained))
 if causal:want[(0,32)]+=12
 got=Counter();active=0;records=0
 for line in lines:
  if line.startswith('R38_ENGRAM_LOOKUP '):
   _,p,n,count=line.split();p,n,count=map(int,(p,n,count))
   assert 0<=count<=4*n
   got[(p,n)]+=1;active+=count;records+=1
 assert got==want and records>0
 assert (active==0 if reject else active>0)
 return {'lookup_batches':records,'accepted_indices':active}
