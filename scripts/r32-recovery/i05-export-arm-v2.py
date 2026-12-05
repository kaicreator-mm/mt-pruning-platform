"""I02 export exact Fusion F16 targets + new adapter updates, preserving every
other byte. No full HF F16 copy or re-quantization. CPU only."""
import pathlib as P,hashlib,json,sys,importlib.util
import numpy as np,torch
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i02-fusion-bridge-v1";F=D/"anchor-fusion-v1/k64-q4mp.gguf"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,str(p);return p
def save(p,x):
 with p.open("x") as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
torch.set_num_threads(2)
arm=sys.argv[1];assert arm in ("ce","ce_path")
W=D/"i04-matched-path-v2";O=W/arm
ph="be4af1f7de320b8cea8168ba0fd3ac3f686fc7d7d097eeaa43ba2d7e26835a2b"
pin(W/"plan.json",ph)
complete=json.loads((W/"complete.json").read_text())
assert complete["status"]=="ACTUAL_MATCHED_TWO_ARM_TRAINING_NOT_QUALITY" and complete["plan_sha256"]==ph and set(complete["arms"])=={"ce","ce_path"}
for n,v in complete["arms"].items():
 assert sha(W/n/"steps.jsonl")==v["steps_sha256"] and sha(W/n/"step-000009.pt")==v["checkpoint_sha256"]
 assert json.loads((W/n/"receipt.json").read_text())==v and len((W/n/"steps.jsonl").read_text().splitlines())==9
rec=json.loads(pin(D/"i02-fusion-bridge-v1/result.json","1ef4de312e9ee898b0d3282d386f1ca334a91415b4a3820d36fca9f9c4d76153").read_text())
ck=torch.load(pin(O/"step-000009.pt",complete["arms"][arm]["checkpoint_sha256"]),map_location="cpu",weights_only=True)
assert ck["schema"]=="r32-fusion-f16-target-bridge-v1" and ck["step"]==9 and ck["arm"]==arm and ck["plan_sha256"]==ph
rec["checkpoint_sha256"]=complete["arms"][arm]["checkpoint_sha256"]
assert ck["anchor_sha256"]=="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
pin(F,ck["anchor_sha256"]);ad=ck["adapters"]
p=pin(R/"r30-k64-distill-v2/merge-v3.py","61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77")
s=importlib.util.spec_from_file_location("mapping",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
mapping=m.pairs();reader=gguf.GGUFReader(F);ts={t.name:t for t in reader.tensors}
assert len(mapping)==336 and len(ts)==766 and set(ad)=={q["key"]+v for q in mapping for v in (".A",".B")}
patch=O/"k64-q4mp.gguf";assert not patch.exists()
digest=hashlib.sha256();source=hashlib.sha256();stats=[]
# Zero-adapter export is a byte copy of the anchor; verify explicit zero arithmetic
# on every target (non-target ranges preserved byte for byte).
with F.open("rb") as i,patch.open("xb") as o:
 def copy(n):
  while n:
   b=i.read(min(n,8<<20));assert b;source.update(b);digest.update(b);o.write(b);n-=len(b)
 for q in sorted(mapping,key=lambda q:ts[q["gg"]].data_offset):
  t=ts[q["gg"]];w=np.array(t.data,copy=True);assert w.dtype==np.float16
  raw=w.tobytes();assert hashlib.sha256(raw).hexdigest()==rec["target_hashes"][q["gg"]]
  a,b=ad[q["key"]+".A"],ad[q["key"]+".B"];assert tuple(w.shape)==(b.shape[0],a.shape[1])
  v=torch.from_numpy(w).float()
  zero=(v+torch.zeros_like(v)).to(torch.float16).numpy()
  # Signed zero differences, if present, are numeric equality only. True no-op
  # export copies original bytes rather than adding zeros.
  assert np.array_equal(zero,w)
  z=(v+(b@a)*2.).to(torch.float16).numpy();assert np.isfinite(z).all()
  payload=z.tobytes();assert len(payload)==len(raw)==t.n_bytes
  copy(int(t.data_offset)-i.tell());old=i.read(len(raw));assert old==raw;source.update(old);o.write(payload);digest.update(payload)
  stats.append(dict(name=q["gg"],offset=int(t.data_offset),length=len(raw),zero_arithmetic_byte_equal=zero.tobytes()==raw,changed=int(np.count_nonzero(z!=w)),sha256=hashlib.sha256(payload).hexdigest()))
 copy(F.stat().st_size-i.tell())
assert source.hexdigest()==ck["anchor_sha256"] and sha(patch)==digest.hexdigest() and patch.stat().st_size==F.stat().st_size
ot={t.name:t for t in gguf.GGUFReader(patch).tensors};assert set(ot)==set(ts)
changed={q["name"]:q for q in stats};untouched=0
for k,t in ot.items():
 assert (t.tensor_type,t.data.shape,t.data_offset,t.n_bytes)==(ts[k].tensor_type,ts[k].data.shape,ts[k].data_offset,ts[k].n_bytes)
 h=hashlib.sha256(t.data.tobytes()).hexdigest()
 if k in changed:assert h==changed[k]["sha256"]
 else:assert h==hashlib.sha256(ts[k].data.tobytes()).hexdigest();untouched+=1
assert untouched==430 and sum(q["changed"] for q in stats)>0
result=dict(status="ACTUAL_I05_MATCHED_PATH_EXPORT",arm=arm,plan_sha256=ph,anchor_sha256=ck["anchor_sha256"],checkpoint_sha256=rec["checkpoint_sha256"],output_sha256=digest.hexdigest(),output_bytes=patch.stat().st_size,targets=336,untouched=430,changed_elements=sum(q["changed"] for q in stats),zero_arithmetic_byte_equal=sum(q["zero_arithmetic_byte_equal"] for q in stats),stats=stats,limits="Export overlays actual updated adapters onto exact Fusion F16 targets, all other bytes copied. NF4 training vs MP inference not equivalent. No-op copies original anchor. Actual matched 9-step arm; generation next, not quality.")
save(O/"export-result.json",result);print("RESULT",sha(O/"export-result.json"),json.dumps({k:v for k,v in result.items() if k!="stats"}),flush=True)
