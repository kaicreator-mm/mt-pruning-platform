"""Read-only exact GGUF header and selection-bias inspection. Never builds a model."""
import pathlib,hashlib,json,struct,math,importlib.util
P=pathlib.Path;R=P.home()/".cache/mt-pruning";S=P.home()/"mt-pruning-r25-pilot/docs/research/r20-p13-direct-gguf-slice.py"
def need(x,m):
 if not x:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def plan(a,b,mask):
 out=[]
 for i,(x,y) in enumerate(zip(a,b)):
  need(math.isfinite(x),"nonfinite source bias")
  need(i in mask or y==float("-inf"),"removed mask")
  need(i not in mask or struct.pack("<f",x)==struct.pack("<f",y),"retained bias")
  out.append(y)
 return out
def selftest():
 a=[float(i)/100 for i in range(128)];k=set(range(96));b=[v if i in k else -math.inf for i,v in enumerate(a)]
 assert len(plan(a,b,k))==128
 for i,v in ((0,math.nan),(0,-math.inf),(100,0.0),(1,1.0)):
  c=b[:];c[i]=v
  try:plan(a,c,k)
  except ValueError:pass
  else:raise AssertionError("bad mask accepted")
def main():
 selftest();need(sha(S.read_bytes())=="7ad4ad5049c0112f96f8984b57547254c4974dab29e1739fe27d5530b2ec176f","slicer")
 spec=importlib.util.spec_from_file_location("slice",S);s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
 src=R/"gguf-r20-r1/k128-f16.gguf";dst=R/"gguf-r20-r1/k96-f16.gguf"
 mask=json.loads((R/"run-d01b-r19/selection.json").read_bytes())["candidates"]["96"]["kept"]
 need(s.canon(mask)=="23d615b5f6e33af73c008729a34b3a0dbe9713508a5fd299b72ee9559180e8e7","mask")
 h=s.parse(src);q=s.parse(dst);s.profile(h,128,48,2048,768,8);s.profile(q,96,48,2048,768,8)
 need(set(mask)==set(map(str,range(1,48))),"layers")
 fields={}
 for k,(t,p,v) in h["fields"].items():
  if k.startswith("hy_v3.") and any(w in k for w in ("expert","gating","group")):
   fields[k]=dict(type=t,value=struct.unpack_from("<f",h["raw"],p)[0] if t==6 else h["raw"][p]!=0 if t==7 else v)
 a={t["name"]:t for t in h["tensors"]};b={t["name"]:t for t in q["tensors"]}
 rows=[]
 with src.open("rb") as f,dst.open("rb") as g:
  for l in range(1,48):
   n=f"blk.{l}.exp_probs_b";x,y=a[n],b[n];k=mask[str(l)];need(len(k)==96 and k==sorted(set(k)),"ids")
   f.seek(h["start"]+x["off"]);raw=f.read(512)
   g.seek(q["start"]+y["off"]);compact=g.read(384)
   need(len(raw)==512 and len(compact)==384 and b"".join(raw[i*4:i*4+4] for i in k)==compact,"retained bias bytes")
   vals=struct.unpack("<128f",raw);proposed=[v if i in k else -math.inf for i,v in enumerate(vals)];plan(vals,proposed,set(k))
   after=struct.pack("<128f",*proposed)
   need(all(after[i*4:i*4+4]==raw[i*4:i*4+4] for i in k),"preserved bytes")
   rows.append(dict(layer=l,source_offset=h["start"]+x["off"],source_bias_sha256=sha(raw),compact_bias_sha256=sha(compact),proposed_bias_sha256=sha(after),removed_count=32))
 print(json.dumps(dict(status="READ_ONLY_BIAS_PLAN_NOT_ARTIFACT_OR_EQUIVALENCE",source_header_sha256=sha(h["raw"]),compact_header_sha256=sha(q["raw"]),source_bytes=h["size"],compact_bytes=q["size"],metadata=fields,layers=rows,negative_tests=4,limits="Only headers and 47 small bias tensors read. No full weight digest, no model construction, no model inference. Proposed -inf bias must be reviewed and tested in actual backend."),sort_keys=True,indent=2))
if __name__=="__main__":main()
