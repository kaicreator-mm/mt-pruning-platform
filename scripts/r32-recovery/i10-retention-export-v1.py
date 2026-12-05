"""I02 export exact Fusion F16 targets + new adapter updates, preserving every
other byte. No full HF F16 copy or re-quantization. CPU only."""
import pathlib as P,hashlib,json,sys,importlib.util
import numpy as np,torch
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";ARM=sys.argv[1] if len(sys.argv)==2 else "";assert ARM in ("ce","retain");O=D/f"i10-retention-train-{ARM}-v1";F=D/"anchor-fusion-v1/k64-q4mp.gguf"
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,str(p);return p
def save(p,x):
 with p.open("x") as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
torch.set_num_threads(2)
# Both arm terminal receipts and identical plans (except arm and weight) required.
plans={};results={}
for arm in ("ce","retain"):
 d=D/f"i10-retention-train-{arm}-v1"
 r=json.loads((d/"result.json").read_text())
 p=json.loads(pin(d/"plan.json",r["plan_sha256"]).read_text())
 assert p["arm"]==arm and p["weight"]==({"ce":0.,"retain":1.}[arm])
 assert r["status"]=="ACTUAL_I10_MATCHED_RETENTION_ARM" and r["optimizer_steps"]==11
 assert p["steps"]==11 and p["seed"]==127 and p["lr"]==5e-5
 assert p["recovery_sha256"]=="255a56d11b1bee44b7fc015d682db530cd6e292f14f11a801cf706194b737472"
 assert p["retain_sha256"]=="8cfedd02adc736e16faac191a7639b86a6e3871f4fd04e44a14458c899f325fd"
 assert p["cache_sha256"]=="1a02c4394a09a06236d2d4ac7f5aa48dcd9d33e42dbfd3f6a032f48330cd08a1"
 schedule=json.loads(pin(D/"i10-retention-schedule-v1/schedule.json","ff106c1ba89c4f39636b0bd60b27c01c575b3ed234adedc2ab2d3fdf80ad579a").read_text())
 assert p["schedule_sha256"]=="ff106c1ba89c4f39636b0bd60b27c01c575b3ed234adedc2ab2d3fdf80ad579a"
 assert [s["step"] for s in r["terms"]]==list(range(1,12))
 assert all(np.isfinite(s["grad_norm"]) and s["grad_norm"]>0 for s in r["terms"])
 assert all([s["ce"][k]["id"] for k in ("zh-my","my-zh")]==ids["recovery"] and [s["retention"][k]["id"] for k in ("zh-my","my-zh")]==ids["retention"] and all(np.isfinite(v["kl"]) and v["kl"]>=-1e-5 for v in s["retention"].values()) for s,ids in zip(r["terms"],schedule["steps"]))
 assert r["changed_adapter_tensors"]>0
 plans[arm]={k:v for k,v in p.items() if k not in ("arm","weight")}
 results[arm]=r
assert plans["ce"]==plans["retain"]
assert results["ce"]["target_hashes"]==results["retain"]["target_hashes"]
assert results["ce"]["checkpoint_sha256"]!=results["retain"]["checkpoint_sha256"]
rec=results[ARM]
ck=torch.load(pin(O/"step-000011.pt",rec["checkpoint_sha256"]),map_location="cpu",weights_only=True)
assert ck["schema"]=="r32-fusion-f16-target-bridge-v1" and ck["step"]==11
assert all(torch.isfinite(x).all().item() for x in ck["adapters"].values())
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
  delta=(b.float()@a.float())*2.
  z=w if torch.count_nonzero(delta).item()==0 else (v+delta).to(torch.float16).numpy();assert np.isfinite(z).all()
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
result=dict(status="ACTUAL_I10_MATCHED_ARM_EXPORT",arm=ARM,training_result_sha256=sha(O/"result.json"),anchor_sha256=ck["anchor_sha256"],checkpoint_sha256=rec["checkpoint_sha256"],output_sha256=digest.hexdigest(),output_bytes=patch.stat().st_size,targets=336,untouched=430,changed_elements=sum(q["changed"] for q in stats),zero_arithmetic_byte_equal=sum(q["zero_arithmetic_byte_equal"] for q in stats),stats=stats,limits="Export overlays actual updated adapters onto exact Fusion F16 targets, all other bytes copied. NF4 training vs MP inference not equivalent. No-op copies original anchor. Actual load/generation next, not quality.")
save(O/"export-result.json",result);print("RESULT",sha(O/"export-result.json"),json.dumps({k:v for k,v in result.items() if k!="stats"}),flush=True)
