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
LABEL_POLICY="R27_PINNED_CONVERTER_LABELS_V1"
LABELS={
 "general.name":("08ae9acea91abe265c6236e757e49d8851e1ce06","K96"),
 "general.size_label":("128x1.9B","96x1.9B"),
}
def string_raw(x):
 b=x.encode("utf-8");return (8,struct.pack("<Q",len(b))+b)
def prepare_headers(src,dst,mask,s,*,label_policy=None,experts=128,layers=48,hidden=2048,width=768,top=8):
 h,_,planned,_,k=s.plan(src,mask,experts=experts,layers=layers,hidden=hidden,width=width,top=top)
 q=s.parse(dst);s.profile(q,k,layers,hidden,width,top)
 a=raw_fields(h);z=raw_fields(q);labels={}
 if label_policy is not None:
  need(label_policy==LABEL_POLICY,"unknown metadata policy")
  need(set(a)-set(z)=={"general.finetune"} and not set(z)-set(a),"exact converter label key difference")
  for n,(before,after) in LABELS.items():
   need(a.get(n)==string_raw(before) and z.get(n)==string_raw(after),"unexpected converter label "+n)
   labels[n]={"source":before,"compact":after}
  ty,raw=a["general.finetune"];need(ty==8 and len(raw)>=8 and len(raw)==8+struct.unpack_from("<Q",raw)[0],"finetune string field")
  raw[8:].decode("utf-8")
  labels["general.finetune"]={"source_type":8,"source_raw_sha256":hashlib.sha256(raw).hexdigest(),"compact":"ABSENT"}
  for n in (*LABELS,"general.finetune"):a.pop(n);z.pop(n,None)
 else:need(set(a)==set(z),"metadata keys")
 a["hy_v3.expert_count"]=(4,struct.pack("<I",k))
 need(set(a)==set(z),"non-label metadata keys")
 differences=sorted(n for n in a if a[n]!=z[n]);need(not differences,"non-expert metadata differs: "+str(differences))
 actual={x["name"]:x for x in q["tensors"]}
 need(set(actual)=={x["name"] for x in planned},"tensor inventory")
 for p in planned:
  v=actual[p["name"]];need(all(p[k]==v[k] for k in ("dims","type","bytes")),"tensor descriptor "+p["name"])
 receipt=dict(metadata_policy=label_policy or "EXPERT_COUNT_ONLY",metadata_equal_except_expert_count=label_policy is None,
  metadata_label_differences=labels,source_header_sha256=hashlib.sha256(h["raw"]).hexdigest(),
  compact_header_sha256=hashlib.sha256(q["raw"]).hexdigest(),tensor_descriptors_verified=len(planned))
 return h,q,planned,actual,receipt
def header_check(src,dst,mask,s,**kw):
 # Pinned slicer parser caps each header at 64 MiB. No tensor payload is read.
 return prepare_headers(src,dst,mask,s,**kw)[-1]
def compare(src,dst,mask,s,*,label_policy=None,experts=128,layers=48,hidden=2048,width=768,top=8):
 h,q,planned,actual,receipt=prepare_headers(src,dst,mask,s,label_policy=label_policy,experts=experts,layers=layers,hidden=hidden,width=width,top=top)
 digests={}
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
 return dict(status="ALL_TENSOR_BYTES_VERIFIED_NOT_FORWARD_EQUIVALENCE",tensors_verified=len(digests),tensor_sha256=digests,**receipt)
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
