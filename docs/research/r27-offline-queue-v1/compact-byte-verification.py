"""Independent read-only comparison of compact tensor bytes to original-ID slices."""
import pathlib,hashlib,struct,importlib.util,sys,tempfile
P=pathlib.Path
def need(x,m):
 if not x:raise ValueError(m)
def raw_fields(h):
 a=list(h["fields"].items());out={}
 for j,(name,(ty,pos,v)) in enumerate(a):
  end=h["kvend"] if j+1==len(a) else a[j+1][1][1]-12-len(a[j+1][0].encode("utf-8"))
  need(pos<=end<=h["kvend"],"metadata range");out[name]=(ty,h["raw"][pos:end])
 return out
def compare(src,dst,mask,s,*,experts=128,layers=48,hidden=2048,width=768,top=8):
 h,_,planned,_,k=s.plan(src,mask,experts=experts,layers=layers,hidden=hidden,width=width,top=top)
 q=s.parse(dst);s.profile(q,k,layers,hidden,width,top)
 a=raw_fields(h);z=raw_fields(q);need(set(a)==set(z),"metadata keys")
 a["hy_v3.expert_count"]=(4,struct.pack("<I",k))
 differences=sorted(n for n in a if a[n]!=z[n]);need(not differences,"non-expert metadata differs: "+str(differences))
 actual={x["name"]:x for x in q["tensors"]};digests={}
 need(set(actual)=={x["name"] for x in planned},"tensor inventory")
 with src.open("rb") as f,dst.open("rb") as g:
  original={x["name"]:x for x in h["tensors"]}
  for p in planned:
   n=p["name"];v=actual[n];need(all(p[k]==v[k] for k in ("dims","type","bytes")),"tensor descriptor "+n)
   g.seek(q["start"]+v["off"]);digest=hashlib.sha256()
   src_tensor=original[n];start=h["start"]+src_tensor["off"]
   suffix=n.split(".",2)[2] if n.startswith("blk.") else ""
   mutable={"exp_probs_b","ffn_gate_inp.weight","ffn_down_exps.weight","ffn_gate_exps.weight","ffn_up_exps.weight"}
   if suffix in mutable:
    layer=n.split(".")[1];need(src_tensor["dims"][-1]==experts and src_tensor["bytes"]%experts==0,"independent expert axis")
    stride=src_tensor["bytes"]//experts;ranges=[(start+i*stride,stride) for i in mask[layer]]
   else:ranges=[(start,src_tensor["bytes"])]
   need(sum(x[1] for x in ranges)==v["bytes"],"independent byte count")
   for off,count in ranges:
    f.seek(off)
    while count:
     x=f.read(min(count,4<<20));y=g.read(len(x));need(bool(x) and x==y,"tensor bytes "+n);digest.update(y);count-=len(x)
   digests[n]=digest.hexdigest()
 return dict(status="ALL_TENSOR_BYTES_VERIFIED_NOT_FORWARD_EQUIVALENCE",tensors_verified=len(digests),metadata_equal_except_expert_count=True,tensor_sha256=digests)
def selftest():
 src_path=P(__file__).resolve().parents[1]/"r20-p13-direct-gguf-slice.py"
 if not src_path.is_file():src_path=P(__file__).with_name("pinned-slicer.py")
 need(hashlib.sha256(src_path.read_bytes()).hexdigest()=="7ad4ad5049c0112f96f8984b57547254c4974dab29e1739fe27d5530b2ec176f","exact slicer")
 spec=importlib.util.spec_from_file_location("pinned_slicer",src_path);s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
 with tempfile.TemporaryDirectory() as d:
  p=P(d);src=p/"source";dst=p/"compact";s.fixture(src);mask={"1":[0,3],"2":[1,2]};kw=dict(experts=4,layers=3,hidden=3,width=2,top=2)
  s.write_new(src,dst,mask,s.sha_file(src),s.canon(mask),0,**kw);r=compare(src,dst,mask,s,**kw);assert r["tensors_verified"]==46
  q=s.parse(dst);t=q["tensors"][0]
  with dst.open("r+b") as f:
   f.seek(q["start"]+t["off"]);v=f.read(1);f.seek(q["start"]+t["off"]);f.write(bytes([v[0]^1]))
  try:compare(src,dst,mask,s,**kw)
  except ValueError:pass
  else:raise AssertionError("nonmatching bytes")
 print("PASS synthetic 46 tensor byte oracle and corruption negative; actual 766 tensors NOT_RUN")
if __name__=="__main__":
 need(sys.argv[1:]==["--selftest"],"REAL CLI DISABLED");selftest()
