"""Decompose explicit path margins; EOS may dominate short artificial continuations."""
import pathlib as P,json,hashlib,struct,collections
import numpy as np
R=P.Path.home()/".cache/mt-pruning";O=R/"r32-capability-recovery-v2/semantic-contrast-v1"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
p=rd(O/"plan.json","31214079abc6f7b5a3e695bf149c7736cde37f2f37482fab4ace8d2ec65ecd46")
r=rd(O/"result.json","9894cdd2f6aafef73fd6d88710a38ea149ccdf2b2a7b006d34ac00057a59b48a")
def path(f,row):
 b=f.read_bytes();s=len(row["prompt"]);k=len(row["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,64,0)
 pos=0;o=24;out=[]
 while True:
  a,=struct.unpack_from("<i",b,o);o+=4
  if a==-1:break
  n,nt=struct.unpack_from("<2i",b,o);o+=8;assert a==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1);pos+=n
  x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4
  if s<=pos<s+k:
   t=row["forced"][pos-s];z=x-x.max();out.append(float(z[t]-np.log(np.exp(z).sum())))
 assert pos==s+k and o==len(b) and len(out)==k and row["forced"][-1]==120025
 return out
rows=[]
for i,row in enumerate(p["rows"]):
 v={}
 for m in ("0","A","F","AF"):
  f=O/m/f"{i}-0.bin";assert sha(f)==r["files"][str(f.relative_to(O))]
  a=path(f,row);assert abs(sum(a)-r["paths"][i]["scores"][m]["logp"])<1e-8
  v[m]={"first":a[0],"middle":sum(a[1:-1]),"eos":a[-1],"without_eos":sum(a[:-1]),"total":sum(a)}
 rows.append(v)
out=[]
for i,(a,b) in enumerate(zip(rows[::2],rows[1::2])):
 item=dict(id=p["rows"][2*i]["id"],kind=p["rows"][2*i]["kind"],margins={m:{k:a[m][k]-b[m][k] for k in a[m]} for m in a})
 out.append(item)
f=O/"margin-decomposition.json"
with f.open("x") as h:json.dump(dict(status="ACTUAL_EXPLICIT_PATH_MARGIN_DECOMPOSITION",source_result_sha256=sha(O/"result.json"),rows=out,limits="First token may not represent a complete fact; middle includes continuation and unequal token lengths; EOS is artificial response termination. No semantic probability or causal attribution."),h,indent=2,allow_nan=False)
print("DECOMP",sha(f),json.dumps(out),flush=True)
