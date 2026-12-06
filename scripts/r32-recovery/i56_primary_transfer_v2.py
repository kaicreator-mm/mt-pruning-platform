"""I56 exact full-mask transfer: primary experts + robust base / Fusion nonexpert tensors.
No new training, mask search, or native200 consumption. Fail closed on donor slot identity.
"""
import pathlib as P, hashlib, json, sys, re, shutil
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';O=D/'i56-primary-transfer-v1'
MODELS={
 'robust_q4':('r28-candidates/robust64-q4_k_m.gguf','b0bcd20f43f76cf4a7a54cc55148413f4962c001508d2209e6d4968409ac4731'),
 'primary_q4':('r31-k64-small-v1/primary-k64/k64-q4_k_m.gguf','e0ff7d1b38aefeb0a16d4bf4864508ff59811059cc9730b0287411cfd261e959'),
 'robust_mp':('r30-k64-distill-v2/mp/robust64-q4mp.gguf','de1f3feca6881f5f62c4ede923f8129ca234db7fc2dc1daa5cbe495cf82f599d'),
 'fusion':('r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf','a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')}
MASKS={'robust':('r28-mask-design/out/mask-robust64.json','b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3'),'primary':('r31-k64-small-v1/mask-primary-K64-v2.json','0a819154c0306d3208220f05d8334d706cf99797964e014706a37c179207aefc')}
ROUTE=re.compile(r'blk\.([1-9]|[1-3][0-9]|4[0-7])\.(exp_probs_b|ffn_gate_inp\.weight|ffn_(gate|up|down)_exps\.weight)$')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,p;return p
def rd(p,h=None):
 if h:pin(p,h)
 return json.loads(p.read_text())
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
def valid_mask(m):
 assert set(m)=={str(i) for i in range(1,48)}
 assert all(len(v)==64 and len(set(v))==64 and all(isinstance(i,int) and 0<=i<128 for i in v) for v in m.values())
def common_slots(a,b):
 assert len(a)==len(set(a))==64 and len(b)==len(set(b))==64
 bm={v:i for i,v in enumerate(b)}
 return [(i,bm[v]) for i,v in enumerate(a) if v in bm]
def layout(t):return (t.tensor_type,tuple(t.shape),t.n_bytes)
def digest(t):return hashlib.sha256(memoryview(t.data).cast('B')).hexdigest()
def main():
 import numpy as np
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 evidence=rd(D/'i55-capacity-evidence-v1/result.json','dcc59576f1c0a909ff3422cc906d1ea4dffad072cf72e895ad21d5d59334de65')
 assert len(evidence['files'])==6600
 assert not O.exists() and shutil.disk_usage(D).free>=40*2**30
 paths={k:pin(R/p,h) for k,(p,h) in MODELS.items()}
 masks={k:rd(R/p,h) for k,(p,h) in MASKS.items()}
 for m in masks.values():valid_mask(m)
 slots={k:common_slots(masks['robust'][k],masks['primary'][k]) for k in masks['robust']}
 assert sum(64-len(x) for x in slots.values())==552
 pri=rd(R/'r31-k64-small-v1/primary-k64/q4-receipt.json')
 assert pri['q4_sha256']==MODELS['primary_q4'][1] and pri['mask_sha256']==MASKS['primary'][1]
 fr=rd(D/'anchor-fusion-v1/receipt.json','9d5338193b9a24472dba17225dfba162d90a0a1d35f6f1560f45e2a87f462e97')
 assert fr['output_sha256']==MODELS['fusion'][1]
 readers={k:gguf.GGUFReader(p) for k,p in paths.items()}
 ts={k:{t.name:t for t in r.tensors} for k,r in readers.items()}
 names=set(ts['fusion']);assert len(names)==766 and all(set(t)==names for t in ts.values())
 routed={k for k in names if ROUTE.fullmatch(k)};assert len(routed)==235
 targets={x['name'] for x in fr['stats']};assert len(targets)==336 and not routed&targets
 untouched=names-routed-targets;assert len(untouched)==195
 # Same Q4 nonrouting tensors establish mask-only control. Same robust MP
 # routed tensors prove actual base and trained recipient preserve slot identity.
 hashes={k:{} for k in ts};common_verified=0
 for name in sorted(names):
  a,b,c,f=[ts[k][name] for k in ('robust_q4','primary_q4','robust_mp','fusion')]
  for k,t in zip(('robust_q4','primary_q4','robust_mp','fusion'),(a,b,c,f)):hashes[k][name]=digest(t)
  assert layout(a)==layout(b) and layout(c)==layout(f)
  if name in routed:
   assert layout(a)==layout(c) and hashes['robust_q4'][name]==hashes['robust_mp'][name]==hashes['fusion'][name]
   layer=ROUTE.fullmatch(name).group(1)
   assert a.data.shape[0]==b.data.shape[0]==64
   for i,j in slots[layer]:
    assert np.array_equal(a.data[i],b.data[j]),(name,i,j,'common original expert payload mismatch')
    common_verified+=1
  else:
   assert hashes['robust_q4'][name]==hashes['primary_q4'][name],(name,'nonrouting Q4 differs')
   if name in untouched:assert layout(a)==layout(c) and hashes['robust_q4'][name]==hashes['robust_mp'][name]==hashes['fusion'][name],name
   else:assert c.data.dtype==f.data.dtype==np.float16 and tuple(a.shape)==tuple(c.shape)
 assert common_verified==sum(map(len,slots.values()))*5
 # Metadata relevant to runtime must match; allow only model name / general quant file type.
 for key in readers['fusion'].fields:
  if not key.startswith('hy_v3.') and not key.startswith('tokenizer.'):continue
  field=readers['fusion'].fields[key]
  for arm in readers:
   other=readers[arm].fields[key]
   assert field.types==other.types and len(field.parts)==len(other.parts) and all(np.array_equal(a,b) for a,b in zip(field.parts,other.parts)),(key,arm)
 O.mkdir(mode=0o700);dump(O/'preflight.json',dict(status='PASS_EXACT_SLOT_AND_NONROUTING_IDENTITY',models=MODELS,masks=MASKS,common_slot_payloads_verified=common_verified,changed_slots=552,layers=47,routed=235,targets=336,other=195,hashes=hashes))
 print('PREFLIGHT',sha(O/'preflight.json'),common_verified,flush=True)
 for arm,base in [('primary_mp','robust_mp'),('primary_fusion','fusion')]:
  path=O/(arm+'.gguf');source=paths[base]
  with source.open('rb') as i,path.open('xb') as o:
   def copy(n):
    assert n>=0
    while n:
     b=i.read(min(n,8<<20));assert b;o.write(b);n-=len(b)
   for name in sorted(routed,key=lambda k:ts[base][k].data_offset):
    t=ts[base][name];copy(int(t.data_offset)-i.tell());i.seek(int(t.n_bytes),1)
    p=memoryview(ts['primary_q4'][name].data).cast('B');assert len(p)==t.n_bytes;o.write(p)
   copy(source.stat().st_size-i.tell())
  assert path.stat().st_size==source.stat().st_size
  out={t.name:t for t in gguf.GGUFReader(path).tensors};assert set(out)==names
  for k,t in out.items():
   a=ts[base][k];assert layout(a)==layout(t) and a.data_offset==t.data_offset
   assert digest(t)==hashes['primary_q4' if k in routed else base][k],k
  rec=dict(status='ACTUAL_EXACT_PRIMARY_MASK_TRANSFER',arm=arm,base=base,base_sha256=MODELS[base][1],primary_donor_sha256=MODELS['primary_q4'][1],mask_sha256=MASKS['primary'][1],model_sha256=sha(path),model_bytes=path.stat().st_size,routed_tensors=235,unchanged_tensors=531,preflight_sha256=sha(O/'preflight.json'),limits='Physical full-mask transfer only; same original expert IDs verified on common slots. Preserve dense train delta; interaction may fail. No quality admission.')
  dump(O/(arm+'-receipt.json'),rec);print('EXPORT',arm,rec['model_sha256'],sha(O/(arm+'-receipt.json')),flush=True)
 assert all(sha(paths[k])==v[1] for k,v in MODELS.items())
 # Reuse I52 exact fixed panel, not native200 and not new training. No selection by outputs.
 p=rd(D/'i52-neural-gap-v1/panel.json','990a62a594dcf3a861ff40196192fbf01cf89989df5640e17a0a631244e2c298')
 assert len(p['rows'])==32
 dump(O/'panel.json',dict(status='I56_FIXED_I52_ALL_32_EXPOSED_RESEARCH',rows=p['rows']))
 print('PANEL',sha(O/'panel.json'),flush=True)
if __name__=='__main__':main()
