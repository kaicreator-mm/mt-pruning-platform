"""I36 export exact Fusion F16 targets + matched prospective source contrast updates, preserving every
other byte. No full HF F16 copy or re-quantization. CPU only."""
import pathlib as P,hashlib,json,sys,importlib.util
import numpy as np,torch
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";ARM=sys.argv[1] if len(sys.argv)==2 else "";assert ARM in ("ce","contrast");O=D/"i36-prospective-recovery-v1"/ARM;F=D/"anchor-fusion-v1/k64-q4mp.gguf"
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
W=D/"i36-prospective-recovery-v1"
train=json.loads(pin(W/"train.json","1f5103269f00306a08986612c5b6b6ac61222d2234566d12105809bbe30e6864").read_text())
by={r["id"]:r for r in train["fit"]};assert len(by)==9 and len(train["schedule"])==9
plans={};results={};bridges={}
for arm in ("ce","contrast"):
 d=W/arm
 r=json.loads((d/"result.json").read_text())
 p=json.loads(pin(d/"plan.json",r["plan_sha256"]).read_text())
 bridge=json.loads((d/"bridge-preflight.json").read_text())
 assert bridge["status"]=="PASS" and bridge["optimizer_updates"]==0
 assert {x["id"] for x in bridge["rows"]}==set(by) and len(bridge["rows"])==9
 assert sum(x["natural_role_fail"] and min(x["source_margins"])<=0 for x in bridge["rows"])>=2
 assert p["arm"]==arm and p["auxiliary_weight"]==({"ce":0.,"contrast":.25}[arm])
 assert r["status"]=="ACTUAL_I36_MATCHED_PROSPECTIVE_PILOT_ARM" and r["changed_adapter_tensors"]>0
 assert p["steps"]==9 and p["seed"]==127 and p["lr"]==5e-5 and p["input_sha256"]==sha(W/"train.json")
 assert p["schedule"]==train["schedule"] and [s["step"] for s in r["terms"]]==list(range(1,10))
 for s,ids in zip(r["terms"],train["schedule"]):
  assert s["pair"]==ids["pair"] and all(s["replay"][k]["id"]==ids[k] for k in ("zh_my","my_zh"))
  assert s["contrast"]["auxiliary_weight"]==p["auxiliary_weight"] and s["contrast"]["ce_weight"]==.125
  assert all(np.isfinite(v["nll"]) for v in s["replay"].values()) and all(np.isfinite(v) for v in s["contrast"]["source_margins"]) and np.isfinite(s["grad_norm"]) and s["grad_norm"]>0
  assert [s["replay"][k]["weight"] for k in ("zh_my","my_zh")]==[.5,.25]
 pin(d/"step-000009.pt",r["checkpoint_sha256"])
 plans[arm]={k:v for k,v in p.items() if k not in ("arm","auxiliary_weight")};results[arm]=r;bridges[arm]=bridge
assert plans["ce"]==plans["contrast"] and bridges["ce"]==bridges["contrast"]
assert results["ce"]["target_hashes"]==results["contrast"]["target_hashes"]
assert results["ce"]["checkpoint_sha256"]!=results["contrast"]["checkpoint_sha256"]
rec=results[ARM]
ck=torch.load(pin(O/"step-000009.pt",rec["checkpoint_sha256"]),map_location="cpu",weights_only=True)
assert ck["schema"]=="r32-fusion-f16-target-bridge-v1" and ck["step"]==9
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
result=dict(status="ACTUAL_I36_MATCHED_ARM_EXPORT",arm=ARM,training_result_sha256=sha(O/"result.json"),anchor_sha256=ck["anchor_sha256"],checkpoint_sha256=rec["checkpoint_sha256"],output_sha256=digest.hexdigest(),output_bytes=patch.stat().st_size,targets=336,untouched=430,changed_elements=sum(q["changed"] for q in stats),zero_arithmetic_byte_equal=sum(q["zero_arithmetic_byte_equal"] for q in stats),stats=stats,limits="Export overlays actual updated adapters onto exact Fusion F16 targets, all other bytes copied. NF4 training vs MP inference not equivalent. No-op copies original anchor. Actual load/generation next, not quality.")
save(O/"export-result.json",result);print("RESULT",sha(O/"export-result.json"),json.dumps({k:v for k,v in result.items() if k!="stats"}),flush=True)
