"""CPU-only exact low-rank update geometry; no model inference or training.
Compare pre-F16-rounding LoRA deltas from the two actual I05 checkpoints.
The norm of an update is not proof of its task effect.
"""
import hashlib,importlib.util,json,math,pathlib as P,sys
import numpy as np
import torch
R=P.Path.home()/".cache/mt-pruning"
D=R/"r32-capability-recovery-v2"
O=D/"i08-delta-effect-v1"
ANCHOR="a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
PINS={
 "ce":("3486cf03b3ec4be0a15bc854f44cf6d8f19681f461e60bc50d40414908b03f66","e900bfff75d719ce80291042e88c070dacf0ec6cd0dec608cc82b10abdf3065a"),
 "contrast":("56f50a322b8d32338687b1a2b85d65c0afcc124561edd380d3e08a240f69a2da","7a8dfc59261ab13e843cf1ad83c25a7bc7497d0a92e352812d2a767750e6d38c")}
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""):h.update(b)
 return h.hexdigest()
def pin(p,h):
 assert sha(p)==h,str(p)
 return p
def rd(p,h=None):
 return json.loads((pin(p,h) if h else p).read_text())
def gram(a,b,c,d,scale=2.):
 return float(scale**2*np.trace((b.T@d)@(c@a.T)))
def summarize(rows):
 ce=sum(r["ce_norm2"] for r in rows);ct=sum(r["contrast_norm2"] for r in rows)
 dot=sum(r["dot"] for r in rows);w=sum(r["anchor_norm2"] for r in rows)
 diff=max(0.,ce+ct-2*dot);common=max(0.,(ce+ct+2*dot)/4)
 return dict(targets=len(rows),ce_norm=math.sqrt(ce),contrast_norm=math.sqrt(ct),
   difference_norm=math.sqrt(diff),mean_update_norm=math.sqrt(common),
   difference_to_ce=math.sqrt(diff/ce) if ce else None,
   cosine=dot/math.sqrt(ce*ct) if ce and ct else None,
   ce_relative_anchor=math.sqrt(ce/w) if w else None,
   contrast_relative_anchor=math.sqrt(ct/w) if w else None,
   difference_relative_anchor=math.sqrt(diff/w) if w else None)
def main():
 torch.set_num_threads(2)
 mpath=pin(R/"r30-k64-distill-v2/merge-v3.py","61356d44abb87f5507ae960b08563debc9b9aa0442f8c4b35a98673538010c77")
 spec=importlib.util.spec_from_file_location("mapping",mpath);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 mapping=m.pairs();assert len(mapping)==336
 rec=rd(D/"anchor-fusion-v1/receipt.json","9d5338193b9a24472dba17225dfba162d90a0a1d35f6f1560f45e2a87f462e97")
 f=pin(D/"anchor-fusion-v1/k64-q4mp.gguf",ANCHOR);assert rec["output_sha256"]==ANCHOR
 sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"));import gguf
 reader=gguf.GGUFReader(f);ts={t.name:t for t in reader.tensors};assert len(ts)==766
 stat={x["name"]:x for x in rec["stats"]};assert set(stat)=={q["gg"] for q in mapping}
 arms={}
 for arm,(ckh,rh) in PINS.items():
  o=D/f"i05-{arm}-v2";r=rd(o/"result.json",rh);assert r["checkpoint_sha256"]==ckh
  x=torch.load(pin(o/"step-000011.pt",ckh),map_location="cpu",weights_only=True)
  assert x["anchor_sha256"]==ANCHOR and x["step"]==11
  arms[arm]=x["adapters"];assert set(arms[arm])=={q["key"]+s for q in mapping for s in (".A",".B")}
 rows=[]
 for q in mapping:
  k=q["key"];name=q["gg"];t=ts[name];w=np.asarray(t.data)
  assert w.dtype==np.float16 and hashlib.sha256(w.tobytes()).hexdigest()==stat[name]["sha256"]
  a,b,c,d=[arms[arm][k+s].detach().numpy().astype(np.float64) for arm in ("ce","contrast") for s in (".A",".B")]
  assert a.shape==c.shape and b.shape==d.shape and a.shape[0]==b.shape[1] and (b.shape[0],a.shape[1])==w.shape
  assert all(np.isfinite(x).all() for x in (a,b,c,d))
  ce=gram(a,b,a,b);ct=gram(c,d,c,d);dot=gram(a,b,c,d);diff=ce+ct-2*dot
  assert min(ce,ct,diff)>-1e-10
  norm=0.;flat=w.reshape(-1)
  for i in range(0,flat.size,1<<18):
   x=flat[i:i+(1<<18)].astype(np.float64);assert np.isfinite(x).all();norm+=float(np.dot(x,x))
  layer=int(name.split(".")[1]);component="attention" if ".attn_" in name else ("dense_ffn" if layer==0 else "shared_ffn")
  rows.append(dict(name=name,layer=layer,component=component,ce_norm2=ce,contrast_norm2=ct,dot=dot,difference_norm2=max(0.,diff),anchor_norm2=norm))
 assert len(rows)==336
 total=summarize(rows);components={c:summarize([r for r in rows if r["component"]==c]) for c in ("attention","dense_ffn","shared_ffn")}
 layers={str(l):summarize([r for r in rows if r["layer"]==l]) for l in range(48)}
 ranking=sorted(layers,key=lambda l:-layers[l]["difference_norm"])
 result=dict(status="ACTUAL_I08_LOW_RANK_UPDATE_GEOMETRY",checkpoint_pins=PINS,anchor_sha256=ANCHOR,summary=total,components=components,layers=layers,top_difference_layers=ranking[:8],targets=rows,limits="Analytic float64 Gram geometry of pre-rounding 2BA deltas; not exact rounded GGUF delta geometry. Mean of two updates is descriptive, not a causal decomposition. Norm does not establish task contribution. No routed experts or router weights updated; no inference or training.")
 O.mkdir(mode=0o700)
 p=O/"result.json"
 with p.open("x") as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
 print("RESULT",sha(p),json.dumps(dict(summary=total,components=components,top_layers=[(l,layers[l]) for l in ranking[:8]])),flush=True)
if __name__=="__main__":main()
