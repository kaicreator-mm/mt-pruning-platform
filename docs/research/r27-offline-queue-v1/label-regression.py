"""Synthetic tiny GGUF label-policy regression. No actual model paths."""
import importlib.util,pathlib,tempfile,struct,hashlib,sys,json
P=pathlib.Path
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
root=P(__file__).resolve().parent
s=load("pinned_slicer",root.parent/"r20-p13-direct-gguf-slice.py");v=load("oracle",root/"compact-byte-verification.py")
assert hashlib.sha256((root.parent/"r20-p13-direct-gguf-slice.py").read_bytes()).hexdigest()=="7ad4ad5049c0112f96f8984b57547254c4974dab29e1739fe27d5530b2ec176f"
kw=dict(experts=4,layers=3,hidden=3,width=2,top=2);mask={"1":[0,3],"2":[1,2]}
def rewrite(src,dst,change):
 h=s.parse(src);fields=v.raw_fields(h);change(fields)
 kv=b"".join(s.string(n)+s.pack("I",t)+raw for n,(t,raw) in fields.items())
 table=b"".join(s.string(t["name"])+s.pack("I",len(t["dims"]))+s.pack("Q"*len(t["dims"]),*t["dims"])+s.pack("IQ",t["type"],t["off"]) for t in h["tensors"])
 header=b"GGUF"+s.pack("IQQ",3,len(h["tensors"]),len(fields))+kv+table
 data=src.read_bytes()[h["start"]:]
 dst.write_bytes(header+b"\0"*(s.align(len(header),h["alignment"])-len(header))+data)
def fail(fn):
 try:fn()
 except (ValueError,UnicodeError):return
 raise AssertionError("expected rejection")
with tempfile.TemporaryDirectory() as d:
 p=P(d);base=p/"base";compact=p/"compact";src=p/"src";dst=p/"dst"
 s.fixture(base);s.write_new(base,compact,mask,s.sha_file(base),s.canon(mask),0,**kw)
 def labels(f,side):
  for k,vs in v.LABELS.items():f[k]=v.string_raw(vs[side])
  if side==0:f["general.finetune"]=v.string_raw("original-revision")
 rewrite(base,src,lambda f:labels(f,0));rewrite(compact,dst,lambda f:labels(f,1))
 pol=dict(label_policy=v.LABEL_POLICY,**kw)
 fail(lambda:v.compare(src,dst,mask,s,**kw))
 receipt=v.header_check(src,dst,mask,s,**pol);assert receipt["tensor_descriptors_verified"]==46 and receipt["metadata_equal_except_expert_count"] is False
 result=v.compare(src,dst,mask,s,**pol);assert result["tensors_verified"]==46 and all(result[k]==x for k,x in receipt.items())
 print("PASS exact three-label difference, strict policy still rejects; header-only and full tensor receipts agree")
 mutations=[
  lambda f:f.__setitem__("general.name",v.string_raw("arbitrary")),
  lambda f:f.__setitem__("general.size_label",v.string_raw("95x1.9B")),
  lambda f:f.__setitem__("general.finetune",v.string_raw("unexpected")),
  lambda f:f.pop("general.name"),
  lambda f:f.__setitem__("test.extra",v.string_raw("unknown")),
  lambda f:f.pop("test.array"),
  lambda f:f.__setitem__("test.array",(9,struct.pack("<IQ",8,1)+s.string("different"))),
  lambda f:f.__setitem__("hy_v3.expert_count",(4,struct.pack("<I",3))),
  lambda f:f.__setitem__("general.name",(4,struct.pack("<I",96))),
 ]
 for i,m in enumerate(mutations):
  z=p/("neg"+str(i));rewrite(dst,z,m);fail(lambda:v.header_check(src,z,mask,s,**pol))
 z=p/"source-wrong-finetune-type";rewrite(src,z,lambda f:f.__setitem__("general.finetune",(4,struct.pack("<I",1))));fail(lambda:v.header_check(z,dst,mask,s,**pol))
 z=p/"wrong-policy";fail(lambda:v.header_check(src,dst,mask,s,label_policy="ALLOW_ANYTHING",**kw))
 # Model bytes corruption is invisible to header-only check, and rejected by full oracle.
 z=p/"payload-corrupt";z.write_bytes(dst.read_bytes());h=s.parse(z);t=h["tensors"][0]
 with z.open("r+b") as f:f.seek(h["start"]+t["off"]);b=f.read(1);f.seek(h["start"]+t["off"]);f.write(bytes([b[0]^1]))
 assert v.header_check(src,z,mask,s,**pol)==receipt
 fail(lambda:v.compare(src,z,mask,s,**pol))
 print("PASS 12 negatives: exact label values/types/keys, nonlabel metadata, policy and payload corruption")
