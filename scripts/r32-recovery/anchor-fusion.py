"""R32 delivery-first deployed-weight fusion, no optimizer and no LoRA factor averaging."""
import pathlib as P,json,hashlib,sys,shutil,math
import numpy as np
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"anchor-fusion-v1";V=R/"r30-k64-distill-v2";DEL=R/"r30-distill-v3/delivery"
B=V/"mp/robust64-q4mp.gguf";A=DEL/"r30-distill-v3-lr1e4-s214/k64-q4mp.gguf";N=DEL/"r30-r31-scale-wave01-risk-v1-s250/k64-q4mp.gguf"
pins={str(B):"de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d",str(A):"e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956",str(N):"b4f307f1307a859a220ae15ffd727a8595cf74ff7a20d07a57bab6ddc2ac0667"}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def rd(p):return json.loads(p.read_text())
def check(p,h):assert sha(p)==h,str(p)
def save(p,x):
 with p.open("x") as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
 return sha(p)
def targets():
 out=set()
 for l in range(48):
  for n in ("attn_q","attn_k","attn_v","attn_output"):out.add(f"blk.{l}.{n}.weight")
  for n in ("gate","up","down"):out.add(f"blk.{l}.ffn_{n}"+("_shexp" if l else "")+".weight")
 assert len(out)==336;return out
def run():
 lease=rd(P.Path.home()/".cache/v100-shared-lease/lease.json");assert lease["project"]=="mt-pruning-platform" and lease["kind"]=="cpu" and lease["batch"]=="r32-anchor-fusion-build-v1"
 for x,h in pins.items():check(P.Path(x),h)
 for p,h in [(A,"55725e5b133bd369770e40c542b37c7f934388d2d598dd9b2d2b1b8728ccc563"),(N,"076486faa542f1846ed7ecc91dedbbef05f94c2c06cd37a4f21318c07f74bc15")]:
  m=p.parent/"merge-receipt.json";check(m,h);q=rd(m);v=rd(p.parent/"q4mp-receipt.json")
  assert q["mask_sha256"]=="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3" and q["source_gguf_sha256"]=="b6e7a8985534f6434e100459bf499235f8234a83b7d6cfc3489fdcf6c559e6bb"
  assert v["q4mp_sha256"]==pins[str(p)] and v["verify"]=="PASS_MIXED_PRECISION_PROVENANCE" and v["same_untouched"]==430
  assert {x["name"] for x in q["merge_stats"]}==targets()
 sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"))
 import gguf
 readers=[gguf.GGUFReader(p) for p in (B,A,N)];tables=[{t.name:t for t in z.tensors} for z in readers];b,a,n=tables
 assert all(len(x)==766 and set(x)==set(a) for x in tables) and targets()<=set(a)
 def meta(t):return (int(t.tensor_type),tuple(t.data.shape),int(t.n_bytes),int(t.data_offset))
 for k in a:assert meta(a[k])==meta(b[k])==meta(n[k]),k
 assert B.stat().st_size==A.stat().st_size==N.stat().st_size==11294002976
 def digest(t):return hashlib.sha256(memoryview(np.ascontiguousarray(t.data)).cast("B")).hexdigest()
 untouched={}
 for k in sorted(set(a)-targets()):
  h=digest(a[k]);assert digest(b[k])==digest(n[k])==h,k;untouched[k]=h
 assert len(untouched)==430
 assert shutil.disk_usage(O.parent).free>2*A.stat().st_size
 O.mkdir(mode=0o700);out=O/"k64-q4mp.gguf";scratch=O/"patches.bin";stats=[]
 # Arithmetic is on the actual F16 deployment weights, not a resumed optimizer or exact unrounded LoRA factors.
 with scratch.open("xb") as f:
  for k in sorted(targets(),key=lambda k:a[k].data_offset):
   x,y,z=b[k],a[k],n[k];assert all(t.tensor_type==gguf.GGMLQuantizationType.F16 and t.data.dtype==np.float16 for t in (x,y,z)),k
   x0=x.data.astype(np.float32);y0=y.data.astype(np.float32);z0=z.data.astype(np.float32)
   da=y0-x0;dn=z0-x0
   new=(y0+np.float32(.5)*dn).astype(np.float16);assert np.isfinite(new).all()
   db=new.astype(np.float32)-x0
   norm=lambda v:float(np.sum(v*v,dtype=np.float64))
   rec={"name":k,"offset":int(y.data_offset),"length":int(y.n_bytes),"scratch_offset":f.tell(),"sha256":hashlib.sha256(new.tobytes()).hexdigest(),"anchor_changed":int(np.count_nonzero(new!=y.data)),"elements":int(new.size),"base_norm2":norm(x0),"anchor_delta_norm2":norm(da),"s250_delta_norm2":norm(dn),"dot":float(np.sum(da*dn,dtype=np.float64)),"fusion_delta_norm2":norm(db)}
   f.write(new.tobytes());stats.append(rec)
 assert len(stats)==336 and sum(x["anchor_changed"] for x in stats)>0
 print("TARGETS",len(stats),"UNTOUCHED",len(untouched),flush=True)
 source=hashlib.sha256();expected=hashlib.sha256()
 with A.open("rb") as src,scratch.open("rb") as sp,out.open("xb") as dst:
  def copy(n,replacement=False):
   while n:
    k=min(n,8<<20);p=src.read(k);assert len(p)==k;source.update(p);q=sp.read(k) if replacement else p;assert len(q)==k;dst.write(q);expected.update(q);n-=k
  for x in stats:
   assert x["offset"]>=src.tell();copy(x["offset"]-src.tell());sp.seek(x["scratch_offset"]);copy(x["length"],True)
  copy(A.stat().st_size-src.tell())
 assert source.hexdigest()==pins[str(A)] and out.stat().st_size==A.stat().st_size and sha(out)==expected.hexdigest()
 ot={t.name:t for t in gguf.GGUFReader(out).tensors};assert set(ot)==set(a)
 for x in stats:assert meta(ot[x["name"]])==meta(a[x["name"]]) and digest(ot[x["name"]])==x["sha256"]
 for k,h in untouched.items():assert meta(ot[k])==meta(a[k]) and digest(ot[k])==h
 scratch.unlink()
 tot=lambda key:sum(x[key] for x in stats)
 summary={"anchor_relative_rms":math.sqrt(tot("anchor_delta_norm2")/tot("base_norm2")),"s250_relative_rms":math.sqrt(tot("s250_delta_norm2")/tot("base_norm2")),"fusion_relative_rms":math.sqrt(tot("fusion_delta_norm2")/tot("base_norm2")),"delta_cosine":tot("dot")/math.sqrt(tot("anchor_delta_norm2")*tot("s250_delta_norm2")),"changed_vs_anchor_fraction":tot("anchor_changed")/tot("elements")}
 print("FUSION_COMPLETE",save(O/"receipt.json",{"status":"COMPLETE_DEPLOYED_F16_TARGET_FUSION_RESEARCH","formula":"fp16(float32(s214)+0.5*(float32(s250)-float32(base)))","inputs":pins,"output_sha256":sha(out),"output_bytes":out.stat().st_size,"target_count":336,"untouched_count":430,"stats":stats,"summary":summary,"limitations":"Deployed F16 target deltas already rounded, not exact unrounded LoRA fusion; no optimizer/resume, no quantization of untouched tensors. Same architecture and mask verified. Historical anchor unchanged. Native quality not yet measured."}),json.dumps(summary),flush=True)
if __name__=="__main__":run()
