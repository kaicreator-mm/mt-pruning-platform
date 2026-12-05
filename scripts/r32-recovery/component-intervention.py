"""R32 deployed component intervention: exact 2x2 anchor/fusion weights.
No optimizer, no new rounding. Two complementary partials plus existing endpoints.
"""
import pathlib as P,json,hashlib,sys,shutil
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"component-intervention-v1"
A=R/"r30-distill-v3/delivery/r30-distill-v3-lr1e4-s214/k64-q4mp.gguf";F=D/"anchor-fusion-v1/k64-q4mp.gguf"
AH="e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956";FH="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
def run():
 lease=read(P.Path.home()/".cache/v100-shared-lease/lease.json");assert lease["project"]=="mt-pruning-platform" and lease["kind"]=="cpu" and lease["batch"]=="r32-component-intervention-build-v1"
 assert sha(A)==AH and sha(F)==FH
 p=D/"anchor-fusion-v1/receipt.json";assert sha(p)=="9d5338193b9a24472dba17225dfba162d90a0a1d35f6f1560f45e2a87f462e97";r=read(p);assert r["output_sha256"]==FH
 sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
 a,f=[{t.name:t for t in gguf.GGUFReader(p).tensors} for p in (A,F)]
 meta=lambda t:(int(t.tensor_type),tuple(t.data.shape),int(t.n_bytes),int(t.data_offset))
 digest=lambda t:hashlib.sha256(memoryview(np.ascontiguousarray(t.data)).cast("B")).hexdigest()
 assert len(a)==len(f)==766 and set(a)==set(f) and all(meta(a[k])==meta(f[k]) for k in a)
 targets={x["name"]:x for x in r["stats"]};assert len(targets)==336
 att={f"blk.{i}.{n}.weight" for i in range(48) for n in ("attn_q","attn_k","attn_v","attn_output")}
 ff=set(targets)-att
 assert len(att)==192 and len(ff)==144 and ff=={f"blk.{i}.ffn_{n}"+("_shexp" if i else "")+".weight" for i in range(48) for n in ("gate","up","down")}
 aa={k:digest(v) for k,v in a.items()};fd={k:digest(v) for k,v in f.items()}
 for k in a:
  if k in targets:assert fd[k]==targets[k]["sha256"] and a[k].tensor_type==gguf.GGMLQuantizationType.F16
  else:assert aa[k]==fd[k],k
 assert A.stat().st_size==F.stat().st_size==11294002976 and shutil.disk_usage(D).free>3*A.stat().st_size
 O.mkdir(mode=0o700);models={}
 for name,selected in (("attention",att),("ffn",ff)):
  out=O/(name+".gguf");expected=hashlib.sha256()
  with A.open("rb") as src,F.open("rb") as fusion,out.open("xb") as dst:
   def cp(n,patch=False):
    while n:
     sz=min(n,8<<20);p=src.read(sz);assert len(p)==sz
     if patch:
      q=fusion.read(sz);assert len(q)==sz
     else:q=p
     dst.write(q);expected.update(q);n-=sz
   for k in sorted(selected,key=lambda k:a[k].data_offset):
    t=a[k];cp(int(t.data_offset)-src.tell());fusion.seek(int(t.data_offset));cp(int(t.n_bytes),True)
   cp(A.stat().st_size-src.tell())
  assert out.stat().st_size==A.stat().st_size and sha(out)==expected.hexdigest()
  got={t.name:t for t in gguf.GGUFReader(out).tensors};assert set(got)==set(a)
  for k,t in got.items():assert meta(t)==meta(a[k]) and digest(t)==(fd[k] if k in selected else aa[k]),k
  models[name]={"sha256":sha(out),"bytes":out.stat().st_size,"selected_count":len(selected),"changed_tensor_count":sum(aa[k]!=fd[k] for k in selected),"other_count":766-len(selected),"selected":sorted(selected)}
  print("BUILT",name,models[name]["sha256"],models[name]["selected_count"],flush=True)
 print("RECEIPT",write(O/"receipt.json",{"status":"ACTUAL_EXACT_COMPLEMENTARY_COMPONENT_INTERVENTIONS","anchor_sha256":AH,"fusion_sha256":FH,"source_receipt_sha256":sha(p),"models":models,"limits":"Two exact byte-range interventions on already rounded deployment weights. Attention Q/K/V/O versus dense/shared FFN increments on s214 anchor. Other weights unchanged; no claim of training independence, universal component contribution or additivity of neural outputs. Existing anchor and full fusion complete the 2x2. Development only."}),flush=True)
if __name__=="__main__":run()
