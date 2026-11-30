"""Full 47-sparse-layer synthetic binary schema test (not a model run)."""
import importlib.util,pathlib,array,struct,math,tempfile,sys
P=pathlib.Path
def module(n,f):
 s=importlib.util.spec_from_file_location(n,P(__file__).with_name(f));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
t=module("trajectory","trajectory.py");no=module("noop","noop-comparator.py")
MASK={str(l):list(range(1,97)) for l in range(1,48)}
def fixture(p,path,observed=True,mutate=None):
 width=96 if path=="compact96" else 128;n=1;nv=4;records=[]
 for l in range(48):
  for j,tag in enumerate(t.TAGS[:1] if l==0 else t.TAGS):
   if not observed:continue
   w=2048 if j in (0,6) else 8 if j in (4,5) else width
   shape=[1,8,n,1] if j==5 else [w,n,1,1]
   if j==4:v=list(range(8)) if path in ("full128","noop128","compact96") else list(range(1,9))
   elif j==5:v=[2.826/8]*8
   elif j in (0,6):v=[.125]*w
   else:
    ids=MASK[str(l)] if width==96 else range(128);v=[float(i)/128 for i in ids]
    if j==3 and path=="masked128":v=[x if i in MASK[str(l)] else -math.inf for i,x in enumerate(v)]
   name=f"{tag}-{l}"
   if mutate and name==mutate:v[0]+=.5
   b=name.encode();records.append(struct.pack("<I",len(b))+b+struct.pack("<iqqqqQ",26 if j==4 else 0,*shape,len(v))+struct.pack("<"+"d"*len(v),*v))
 with p.open("xb") as f:
  f.write(struct.pack("<Iiiii",0x52323731,0,n,nv,len(records))+struct.pack("<4f",1,2,3,4))
  for b in records:f.write(b)
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=P(d);step=dict(position=0,tokens=1);a={}
  for name in ("full128","noop128","masked128","compact96"):
   f=p/name;fixture(f,name)
   a[name]=t.read(f,step,True,96 if name=="compact96" else 128,MASK,"full128" if name=="noop128" else name)
   assert len(a[name][2])==330
  no.exact(a["full128"],a["noop128"],True)
  f,x,y=(a[name] for name in ("full128","masked128","compact96"))
  r=t.compare_routes(f[2],x[2],y[2],1,MASK);assert r["rows"]==47 and r["changed"]==47 and r["set_mismatches"]==0
  assert t.compare_layers(x[2],y[2],1,MASK)["first_nonzero"] is None
  b=p/"bad";fixture(b,"compact96",mutate="ffn_norm-17");z=t.read(b,step,True,96,MASK,"compact96");assert t.compare_layers(x[2],z[2],1,MASK)["first_nonzero"]["layer"]==17
  try:no.exact(y,z,True)
  except ValueError:pass
  else:raise AssertionError("drift accepted")
  b=p/"badroute";fixture(b,"compact96",mutate="ffn_moe_topk-47");z=t.read(b,step,True,96,MASK,"compact96")
  try:t.compare_routes(f[2],x[2],z[2],1,MASK)
  except ValueError:pass
  else:raise AssertionError("invalid ID")
 print("PASS 47-layer synthetic binary trace schema, 330 tensors/path, exact no-op, original-ID remap, intermediate drift and invalid ID controls")
if __name__=="__main__":
 assert sys.argv[1:]==["--selftest"];selftest()
