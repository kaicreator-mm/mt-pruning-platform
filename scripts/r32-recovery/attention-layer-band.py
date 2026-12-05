"""Exact complementary Attention layer-group intervention on s214, no training."""
import pathlib as P,json,hashlib,sys,shutil,struct
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";C=D/"component-intervention-v1";S=D/"semantic-contrast-v1";O=D/"attention-layer-band-v1"
A=R/"r30-distill-v3/delivery/r30-distill-v3-lr1e4-s214/k64-q4mp.gguf";B=C/"attention.gguf"
AH="e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956";BH="a7c03fb9217629581c59f01ae492fd1f9d40d035720011a181aa514dc37698c2"
HOT=set(range(17,26))|set(range(40,48))
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h=None):
 if h:assert sha(p)==h,str(p)
 return json.loads(p.read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
 return sha(p)
def build():
 lease=rd(P.Path.home()/".cache/v100-shared-lease/lease.json");assert lease["project"]=="mt-pruning-platform" and lease["kind"]=="cpu" and lease["batch"]=="r32-attention-band-build-v1"
 assert sha(A)==AH and sha(B)==BH
 prior=rd(C/"receipt.json","54e7f45a2b900bad07139fc8f17642fdf6a8ac356394026ff0ef19fdef475dd4")
 plan=rd(S/"plan.json","31214079abc6f7b5a3e695bf149c7736cde37f2f37482fab4ace8d2ec65ecd46");assert sha(S/"inputs.txt")==plan["input_sha256"]
 rd(C/"factorial-trace-result.json","fb03a5f80fef5313ea4700ed42546a4cbc9e1284b93b073b0b2571b5b4344942")
 rd(S/"margin-decomposition.json","c1177457ab0be5bd40e17a8a4670b2f7073dcea1dd92299f33d786582eb811a1")
 sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
 a,b=[{t.name:t for t in gguf.GGUFReader(p).tensors} for p in (A,B)]
 meta=lambda t:(int(t.tensor_type),tuple(t.data.shape),int(t.n_bytes),int(t.data_offset))
 digest=lambda t:hashlib.sha256(memoryview(np.ascontiguousarray(t.data)).cast("B")).hexdigest()
 assert len(a)==len(b)==766 and set(a)==set(b) and all(meta(a[k])==meta(b[k]) for k in a)
 targets={f"blk.{i}.{n}.weight" for i in range(48) for n in ("attn_q","attn_k","attn_v","attn_output")}
 assert set(prior["models"]["attention"]["selected"])==targets
 h={k:digest(v) for k,v in a.items()};q={k:digest(v) for k,v in b.items()};assert {k for k in a if h[k]!=q[k]}==targets
 hot={k for k in targets if int(k.split(".")[1]) in HOT};other=targets-hot;assert len(hot)==68 and len(other)==124
 assert A.stat().st_size==B.stat().st_size==11294002976 and shutil.disk_usage(D).free>3*A.stat().st_size
 O.mkdir(mode=0o700);models={}
 for name,selected in (("hot",hot),("other",other)):
  out=O/(name+".gguf");expected=hashlib.sha256()
  with A.open("rb") as src,B.open("rb") as ref,out.open("xb") as dst:
   def cp(n,patch=False):
    while n:
     sz=min(n,8<<20);v=src.read(sz);assert len(v)==sz
     if patch:v=ref.read(sz);assert len(v)==sz
     dst.write(v);expected.update(v);n-=sz
   for k in sorted(selected,key=lambda k:a[k].data_offset):
    t=a[k];cp(int(t.data_offset)-src.tell());ref.seek(int(t.data_offset));cp(int(t.n_bytes),True)
   cp(A.stat().st_size-src.tell())
  assert out.stat().st_size==A.stat().st_size and sha(out)==expected.hexdigest()
  z={t.name:t for t in gguf.GGUFReader(out).tensors};assert set(z)==set(a)
  for k,t in z.items():assert meta(t)==meta(a[k]) and digest(t)==(q[k] if k in selected else h[k]),k
  models[name]={"sha256":sha(out),"bytes":out.stat().st_size,"selected":sorted(selected),"changed":len(selected)}
  print("BUILT",name,models[name]["sha256"],len(selected),flush=True)
 print("RECEIPT",save(O/"receipt.json",{"status":"ACTUAL_COMPLEMENTARY_ATTENTION_LAYER_BANDS","anchor":AH,"attention":BH,"hot_layers":sorted(HOT),"other_layers":sorted(set(range(48))-HOT),"models":models,"limits":"Preselected descriptive route/MoE hotspots from historical traces; broad bands not proven causes. Only s214-to-attention deployed delta, not universal layer importance."}),flush=True)
def path(f,row):
 b=f.read_bytes();s=len(row["prompt"]);k=len(row["forced"]);assert struct.unpack_from("<6i",b)==(0x52333231,120832,s,s+k,64,0)
 pos=0;o=24;out=[]
 while True:
  a,=struct.unpack_from("<i",b,o);o+=4
  if a==-1:break
  n,nt=struct.unpack_from("<2i",b,o);o+=8;assert a==pos and nt==0 and n==(min(32,s-pos) if pos<s else 1);pos+=n
  x=np.frombuffer(b,dtype="<f4",count=120832,offset=o).astype(np.float64);o+=120832*4;assert np.isfinite(x).all()
  if s<=pos<s+k:
   t=row["forced"][pos-s];z=x-x.max();out.append(float(z[t]-np.log(np.exp(z).sum())))
 assert pos==s+k and o==len(b) and len(out)==k and row["forced"][-1]==120025
 return {"first":out[0],"middle":sum(out[1:-1]),"eos":out[-1],"without_eos":sum(out[:-1]),"total":sum(out)}
def analyze():
 p=rd(S/"plan.json","31214079abc6f7b5a3e695bf149c7736cde37f2f37482fab4ace8d2ec65ecd46");assert sha(S/"inputs.txt")==p["input_sha256"]
 old=rd(S/"margin-decomposition.json","c1177457ab0be5bd40e17a8a4670b2f7073dcea1dd92299f33d786582eb811a1");r=rd(O/"receipt.json");assert r["status"]=="ACTUAL_COMPLEMENTARY_ATTENTION_LAYER_BANDS"
 files={};v=[]
 for i,row in enumerate(p["rows"]):
  a={}
  for m in ("hot","other"):
   f=O/m/f"{i}-0.bin";files[str(f.relative_to(O))]=sha(f);a[m]=path(f,row)
  v.append(a)
 assert len(files)==24
 out=[]
 for i,(a,b) in enumerate(zip(v[::2],v[1::2])):
  x=old["rows"][i];assert (x["id"],x["kind"])==(p["rows"][2*i]["id"],p["rows"][2*i]["kind"])
  margins={m:{k:a[m][k]-b[m][k] for k in a[m]} for m in a};margins.update({m:x["margins"][m] for m in ("0","A")})
  interaction={k:margins["A"][k]-margins["hot"][k]-margins["other"][k]+margins["0"][k] for k in margins["0"]}
  out.append(dict(id=x["id"],kind=x["kind"],margins=margins,interaction=interaction))
 print("RESULT",save(O/"result.json",{"status":"ACTUAL_MATCHED_ATTENTION_LAYER_BAND_CONTRASTS","receipt_sha256":sha(O/"receipt.json"),"source_plan_sha256":sha(S/"plan.json"),"files":files,"rows":out,"limits":"Six exposed synthetic partial-response pairs, 24 new no-hook paths plus exact historical endpoints. Not free-generation or independent. Deployed weight-band intervention, not causal attribution to any single layer; no training."}),json.dumps(out),flush=True)
if __name__=="__main__":{"build":build,"analyze":analyze}[sys.argv[1]]()
