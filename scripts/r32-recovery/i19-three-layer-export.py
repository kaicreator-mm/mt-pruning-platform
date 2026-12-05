"""I19 physical K64 candidate: replace only three fit-selected I18 layers.
Exact same-size GGUF byte copy; teacher expert/router rows sliced with one
ordered mask. No shared tensors, other layers or metadata modified."""
import pathlib as P,json,hashlib,sys,shutil,os
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i19-three-layer-k64-v1"
A=D/"anchor-fusion-v1/k64-q4mp.gguf";T=R/"r30-fast-teacher-v1/k128-q4_k_m.gguf"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p,h):assert sha(p)==h,str(p);return json.loads(p.read_text())
a_hash="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170";t_hash="5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"
assert sha(A)==a_hash and sha(T)==t_hash
prior=rd(D/"i17-layer-capacity-v1/result.json","67b9935e7b9e7db9f0aab59e4a9124b118cef4d70d3aa02351c29963dbfd75de")
f=rd(D/"i18-uniform-function-v1/result.json","6be51907d92ee968879ee5b6c38bfaf46b0ebe531dc074b110e8adb56937780f")
assert f["functional_screen_pass"] and f["reconstruction_gate"] and f["layers"]==[11,32,41]
assert f["prior_sha256"]==sha(D/"i17-layer-capacity-v1/result.json")
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
a={x.name:x for x in gguf.GGUFReader(A).tensors};t={x.name:x for x in gguf.GGUFReader(T).tensors};assert set(a)==set(t) and len(a)==766
targets={};stats=[];masks={k:list(v) for k,v in prior["masks"]["incumbent"].items()}
for l in f["layers"]:
 k=str(l);mask=sorted(prior["masks"]["uniform"][k]);assert len(mask)==len(set(mask))==64 and min(mask)>=0 and max(mask)<128
 assert set(mask)!=set(masks[k]);masks[k]=mask
 for suffix in ("exp_probs_b","ffn_gate_inp.weight","ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"):
  n=f"blk.{l}.{suffix}";x,y=a[n],t[n]
  assert x.tensor_type==y.tensor_type and x.data.shape[0]==64 and y.data.shape[0]==128 and x.data.shape[1:]==y.data.shape[1:] and x.data.dtype==y.data.dtype
  z=np.ascontiguousarray(y.data[mask]);assert z.nbytes==x.n_bytes
  targets[n]=z;stats.append(dict(name=n,offset=int(x.data_offset),bytes=int(x.n_bytes),old_sha256=hashlib.sha256(x.data.tobytes()).hexdigest(),new_sha256=hashlib.sha256(z.tobytes()).hexdigest()))
assert len(targets)==15 and sum(len(set(v)-set(prior["masks"]["incumbent"][k])) for k,v in masks.items())==88
assert shutil.disk_usage(D).free>2*A.stat().st_size
O.mkdir(mode=0o700);out=O/"k64-q4mp.gguf";stats.sort(key=lambda r:r["offset"])
source=hashlib.sha256();expected=hashlib.sha256()
with A.open("rb") as src,out.open("xb") as dst:
 def cp(n):
  while n:
   k=min(n,8<<20);b=src.read(k);assert len(b)==k;source.update(b);expected.update(b);dst.write(b);n-=k
 for r in stats:
  cp(r["offset"]-src.tell());b=src.read(r["bytes"]);assert hashlib.sha256(b).hexdigest()==r["old_sha256"];source.update(b)
  z=targets[r["name"]];dst.write(memoryview(z).cast("B"));expected.update(memoryview(z).cast("B"))
 cp(A.stat().st_size-src.tell())
 dst.flush();os.fsync(dst.fileno())
assert source.hexdigest()==a_hash and out.stat().st_size==A.stat().st_size and sha(out)==expected.hexdigest()
b={x.name:x for x in gguf.GGUFReader(out).tensors};assert set(b)==set(a)
for k,x in a.items():
 y=b[k];assert (x.tensor_type,x.data.shape,x.n_bytes,x.data_offset)==(y.tensor_type,y.data.shape,y.n_bytes,y.data_offset)
 if k in targets:assert np.array_equal(y.data.view(np.uint8),targets[k].view(np.uint8))
 else:assert hashlib.sha256(x.data.tobytes()).digest()==hashlib.sha256(y.data.tobytes()).digest(),k
mp=O/"mask.json";mp.write_text(json.dumps({"kept":masks},sort_keys=True,indent=2)+"\n")
r=dict(status="COMPLETE_I19_PHYSICAL_CANDIDATE",model_sha256=expected.hexdigest(),bytes=out.stat().st_size,base_sha256=a_hash,teacher_sha256=t_hash,i17_sha256=sha(D/"i17-layer-capacity-v1/result.json"),i18_sha256=sha(D/"i18-uniform-function-v1/result.json"),mask_sha256=sha(mp),layers=f["layers"],changed_slots=88,patched_tensors=15,untouched_tensors=751,stats=stats,limits="Same-size physical research candidate; no quality or runtime promotion.")
rp=O/"receipt.json";rp.write_text(json.dumps(r,sort_keys=True,indent=2)+"\n");print("RESULT",sha(rp),r["model_sha256"],r["bytes"],flush=True)
