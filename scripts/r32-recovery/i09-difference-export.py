"""I09 one fixed intervention: W0 + (Delta_contrast - Delta_CE).
Other three cells W0, W0+C, W0+C+D already evaluated. Pre-rounding
factorial identity; difference of trained updates is not an isolated causal gradient.
CPU only; no new training or hyperparameter search.
"""
import pathlib as P,hashlib,json,sys,importlib.util
import numpy as np,torch
R=P.Path.home()/".cache/mt-pruning";D=R/"r32-capability-recovery-v2";O=D/"i09-difference-only-v1"
F=D/"anchor-fusion-v1/k64-q4mp.gguf"
ANCHOR="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
PINS={"ce":("3486cf03b3ec4be0a15bc854f44cf6d8f19681f461e60bc50d40414908b03f66","e900bfff75d719ce80291042e88c070dacf0ec6cd0dec608cc82b10abdf3065a","21f4a2b5f14417223aa96f0bc99ba8f6e89a36f0878d8f76974363cba0bef6b5","a778e8f97a1d5d79fcf1aaad47d05953fd09e8e34509bca7198476bffe7a6028"),"contrast":("56f50a322b8d32338687b1a2b85d65c0afcc124561edd380d3e08a240f69a2da","7a8dfc59261ab13e843cf1ad83c25a7bc7497d0a92e352812d2a767750e6d38c","200f3736fec8a47e7bce576a2aba301ed40def18b0de32ffbcdc9debda4407bc","a18a390e8dcb5397e3aaf72e0f4fcb7fb51dad13436c5554c53803f3bdf8f501")}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,str(p);return p
def rd(p,h):return json.loads(pin(p,h).read_text())
def save(p,x):
 with p.open("x") as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
def main():
 torch.set_num_threads(2)
 assert not O.exists()
 old=rd(D/"i06-matched-evaluation-v1/paired-result.json","127c7655359309cf8e870359ee687ff1c2d42717e68ca995133f90e9461ca828")
 path=rd(D/"i08-path-effect-v1/result.json","8595cf6b73df1bc6f9b2d205e8c66289639aafb2e49f8677050bb3bb1681a47b")
 geo=rd(D/"i08-delta-effect-v1/result.json","689bbabd5bf605e6038c71026fa5b4a7d21e015bf6402e1c847cd41076d62d0c")
 assert len(path["pairs"])==4 and geo["summary"]["targets"]==336
 assert all(old["summary"]["native"][d]["arms"][a]["corpus_chrf_pp"]<old["summary"]["native"][d]["arms"]["fusion"]["corpus_chrf_pp"] for d in ("zh-my","my-zh") for a in PINS)
 pin(F,ANCHOR)
 p=pin(R/"r30-k64-distill-v2/merge-v3.py","61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77")
 s=importlib.util.spec_from_file_location("mapping",p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 mapping=m.pairs()
 sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
 ts={t.name:t for t in gguf.GGUFReader(F).tensors};assert len(mapping)==336 and len(ts)==766
 arms={};export={};train={};plans={}
 for arm,(ch,rh,eh,mh) in PINS.items():
  d=D/f"i05-{arm}-v2";r=rd(d/"result.json",rh);e=rd(d/"export-result.json",eh)
  assert r["checkpoint_sha256"]==e["checkpoint_sha256"]==ch and e["output_sha256"]==mh and e["anchor_sha256"]==ANCHOR
  ck=torch.load(pin(d/"step-000011.pt",ch),map_location="cpu",weights_only=True)
  assert ck["anchor_sha256"]==ANCHOR and ck["step"]==11 and len(r["terms"])==11
  arms[arm]=ck["adapters"];assert set(arms[arm])=={q["key"]+v for q in mapping for v in (".A",".B")}
  assert all(torch.isfinite(v).all() for v in arms[arm].values())
  export[arm]={v["name"]:v["sha256"] for v in e["stats"]};train[arm]=r["target_hashes"]
  plan=rd(d/"plan.json",r["plan_sha256"]);assert plan["auxiliary_weight"]==({"ce":0.,"contrast":.25}[arm])
  plans[arm]={k:v for k,v in plan.items() if k not in ("arm","auxiliary_weight")}
 assert train["ce"]==train["contrast"] and plans["ce"]==plans["contrast"]
 O.mkdir(mode=0o700)
 patch=O/"k64-q4mp.gguf";digest=hashlib.sha256();source=hashlib.sha256();stats=[]
 with F.open("rb") as i,patch.open("xb") as o:
  def copy(n):
   assert n>=0
   while n:
    b=i.read(min(n,8<<20));assert b;source.update(b);digest.update(b);o.write(b);n-=len(b)
  for q in sorted(mapping,key=lambda q:ts[q["gg"]].data_offset):
   name=q["gg"];t=ts[name];w=np.array(t.data,copy=True);assert w.dtype==np.float16
   raw=w.tobytes();assert hashlib.sha256(raw).hexdigest()==train["ce"][name]
   v=torch.from_numpy(w).float();deltas={}
   for arm in arms:
    a,b=[arms[arm][q["key"]+k].float() for k in (".A",".B")]
    assert tuple(w.shape)==(b.shape[0],a.shape[1])
    delta=(b@a)*2.;z=w if torch.count_nonzero(delta).item()==0 else (v+delta).to(torch.float16).numpy()
    assert hashlib.sha256(z.tobytes()).hexdigest()==export[arm][name],(arm,name,"reconstructed original export")
    deltas[arm]=delta
   diff=deltas["contrast"]-deltas["ce"]
   z=w if torch.count_nonzero(diff).item()==0 else (v+diff).to(torch.float16).numpy()
   assert np.isfinite(z).all()
   payload=z.tobytes();assert len(payload)==len(raw)==t.n_bytes
   copy(int(t.data_offset)-i.tell());old=i.read(len(raw));assert old==raw;source.update(old);o.write(payload);digest.update(payload)
   stats.append(dict(name=name,offset=int(t.data_offset),length=len(raw),changed=int(np.count_nonzero(z!=w)),sha256=hashlib.sha256(payload).hexdigest()))
  copy(F.stat().st_size-i.tell())
 assert source.hexdigest()==ANCHOR and sha(patch)==digest.hexdigest() and patch.stat().st_size==F.stat().st_size
 ot={t.name:t for t in gguf.GGUFReader(patch).tensors};assert set(ot)==set(ts)
 changed={q["name"]:q for q in stats};untouched=0
 for k,t in ot.items():
  assert (t.tensor_type,t.data.shape,t.data_offset,t.n_bytes)==(ts[k].tensor_type,ts[k].data.shape,ts[k].data_offset,ts[k].n_bytes)
  h=hashlib.sha256(t.data.tobytes()).hexdigest()
  if k in changed:assert h==changed[k]["sha256"]
  else:assert h==hashlib.sha256(ts[k].data.tobytes()).hexdigest();untouched+=1
 assert untouched==430 and sum(q["changed"] for q in stats)>0
 result=dict(status="ACTUAL_I09_DIFFERENCE_ONLY_EXPORT",anchor_sha256=ANCHOR,parents=PINS,formula="W0 + 2*(Bcontrast@Acontrast - Bce@Ace), one F16 round",reconstructed_parent_targets=672,output_sha256=digest.hexdigest(),output_bytes=patch.stat().st_size,targets=336,untouched=430,changed_elements=sum(q["changed"] for q in stats),stats=stats,limits="Single fixed unit-scale intervention; pre-rounding factorial identity, not additive outputs or causal decomposition of optimizer. No new training, no promotion.")
 save(O/"export-result.json",result);print("RESULT",sha(O/"export-result.json"),json.dumps({k:v for k,v in result.items() if k!="stats"}),flush=True)
if __name__=="__main__":main()
