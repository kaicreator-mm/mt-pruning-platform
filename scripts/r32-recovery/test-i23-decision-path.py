"""CPU-only synthetic binary tests for I23 scoring; no actual model evidence."""
import importlib.util,hashlib,struct,math,tempfile
from pathlib import Path
import numpy as np
module=Path(__file__).with_name("i23-decision-path.py")
spec=importlib.util.spec_from_file_location("i23",module);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
V=120832;EOS=120025
def capture(p,q,width,levels,first_other=0.,bad=None):
 n=len(q["prompt"]);k=len(q["forced"]);data=bytearray(struct.pack("<6i",0x52333231,V,n,n+k,width,0));pos=0
 while pos<n+k:
  count=min(32,n-pos) if pos<n else 1
  data.extend(struct.pack("<3i",pos,count,0));pos+=count
  x=np.zeros(V,dtype="<f4")
  if n<=pos<n+k:
   x[q["forced"][pos-n]]=levels[pos-n]
   if pos==n:x[2]=first_other
  if bad=="nonfinite" and pos==n:x[0]=np.nan
  data.extend(x.tobytes())
 data.extend(struct.pack("<i",-1))
 if bad=="trailing":data.extend(b"!")
 if bad=="header":data[0]^=1
 p.write_bytes(data)
def oracle(level,other=0.):
 return level-math.log(V-2+math.exp(level)+math.exp(other))
def run():
 checks=[]
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)/"raw.bin";q={"prompt":[],"forced":[1,8,EOS]}
  for width in (64,128):
   for n in (1,32,33,65):
    q["prompt"]=list(range(n));capture(p,q,width,[2.,-1.,5.],3.)
    a=m.score_file(p,q,width);v=[oracle(2,3),oracle(-1),oracle(5)]
    assert max(abs(a[k]-y) for k,y in zip(["first","suffix","eos","sequence","mean"],v+[sum(v),sum(v)/3]))<1e-12
    assert a["first_rank"]==2
    checks.append(f"width{width}/prompt{n}/3tokens")
  q={"prompt":list(range(33)),"forced":[1,EOS]};capture(p,q,64,[1.,4.]);a=m.score_file(p,q,64)
  assert a["suffix"]==0 and abs(a["sequence"]-a["first"]-a["eos"])<1e-12
  checks.append("two-token empty suffix")
  for bad in ("nonfinite","trailing","header","truncated"):
   capture(p,q,64,[1.,4.],bad=bad)
   if bad=="truncated":p.write_bytes(p.read_bytes()[:-12])
   try:m.score_file(p,q,64)
   except (AssertionError,ValueError,struct.error):checks.append("reject "+bad)
   else:raise RuntimeError("not rejected "+bad)
  capture(p,q,64,[1.,4.]);a=m.score_file(p,q,64)
  capture(p,q,64,[3.,4.]);b=m.score_file(p,q,64)
  assert a["first"]!=b["first"] and a["prefix_logits_sha256"]!=b["prefix_logits_sha256"]
  checks.append("mismatched prefix logits detected")
  capture(p,q,64,[1.,9.]);b=m.score_file(p,q,64)
  assert a["prefix_logits_sha256"]==b["prefix_logits_sha256"] and a["eos"]!=b["eos"]
  checks.append("suffix-only change preserves prefix digest")
 print("SYNTHETIC_ONLY",len(checks),checks)
if __name__=="__main__":run()
