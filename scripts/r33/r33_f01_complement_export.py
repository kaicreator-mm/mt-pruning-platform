"""R33 F01 exact two-anchor physical candidate export.
Only run after actual C01 gate and explicit result hash. Reusable for later
admitted candidates of same ordered 64-slot union contract."""
import hashlib,json,os,pathlib as P,re,shutil,sys
import numpy as np
import r33_evidence_import as base
import r33_c01_complement as c
R=base.R;O=c.T/'physical'
ROUTE=re.compile(r'blk\.([1-9]|[1-3][0-9]|4[0-7])\.(exp_probs_b|ffn_gate_inp\.weight|ffn_(gate|up|down)_exps\.weight)$')
def digest(x):return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast('B')).hexdigest()
def splice(mask,primary,fusion,pdata,fdata):
 assert len(mask)==len(set(mask))==len(primary)==len(set(primary))==len(fusion)==len(set(fusion))
 assert pdata.shape==fdata.shape and pdata.dtype==fdata.dtype and pdata.shape[0]==len(mask)
 for e in set(primary)&set(fusion):assert np.array_equal(pdata[primary.index(e)],fdata[fusion.index(e)])
 rows=[]
 for e in mask:
  if e in primary:rows.append(pdata[primary.index(e)])
  else:assert e in fusion;rows.append(fdata[fusion.index(e)])
 return np.ascontiguousarray(np.stack(rows))
def main(pin):
 import gguf
 res=base.js(c.T/'result.json',pin);assert res['status']=='ACTUAL_C01_TWO_ANCHOR_COMPLEMENT_SCREEN' and res['admitted'] is True
 assert 0<res['changed_slots']<=12
 mask=c.load_mask(c.T/'candidate-mask.json',res['mask_sha256'])
 primary=c.load_mask(R/'r31-k64-small-v1/mask-primary-K64-v2.json',c.MP);fusion=c.load_mask(R/'r28-mask-design/out/mask-robust64.json',base.PINS['mask'])
 changed=[k for k in mask if mask[k]!=primary[k]]
 assert all(int(k) in c.LAYERS for k in changed) and all(len(set(mask[k])-set(primary[k]))<=4 for k in changed)
 assert sum(len(set(mask[k])-set(primary[k])) for k in changed)==res['changed_slots']
 assert base.sha(c.PRIMARY)==c.PH and base.sha(c.FUSION)==c.FH
 assert shutil.disk_usage(R).free>=30*2**30 and not O.exists()
 p={x.name:x for x in gguf.GGUFReader(c.PRIMARY).tensors};f={x.name:x for x in gguf.GGUFReader(c.FUSION).tensors};assert len(p)==766 and set(p)==set(f)
 def layout(t):return (t.tensor_type,t.data.shape,t.data.dtype,t.n_bytes,t.data_offset)
 patches={}
 for name,t in p.items():
  m=ROUTE.fullmatch(name)
  if not m or m[1] not in changed:continue
  z=f[name];assert layout(t)[:4]==layout(z)[:4]
  k=m[1];a=splice(mask[k],primary[k],fusion[k],t.data,z.data);assert a.nbytes==t.n_bytes
  patches[name]=a
 assert len(patches)==len(changed)*5
 O.mkdir(mode=0o700);dest=O/'k64-q4mp.gguf';hsrc=hashlib.sha256();hout=hashlib.sha256()
 with c.PRIMARY.open('rb') as src,dest.open('xb') as dst:
  def cp(n):
   assert n>=0
   while n:
    z=src.read(min(n,8<<20));assert z;hsrc.update(z);hout.update(z);dst.write(z);n-=len(z)
  for name in sorted(patches,key=lambda n:p[n].data_offset):
   t=p[name];cp(int(t.data_offset)-src.tell());z=src.read(int(t.n_bytes));assert digest(t.data)==hashlib.sha256(z).hexdigest();hsrc.update(z)
   z=memoryview(patches[name]).cast('B');dst.write(z);hout.update(z)
  cp(c.PRIMARY.stat().st_size-src.tell());dst.flush();os.fsync(dst.fileno())
 assert hsrc.hexdigest()==c.PH and dest.stat().st_size==c.PRIMARY.stat().st_size and base.sha(dest)==hout.hexdigest()
 out={x.name:x for x in gguf.GGUFReader(dest).tensors};assert set(out)==set(p)
 for k,t in out.items():
  assert layout(t)==layout(p[k]);assert digest(t.data)==digest(patches.get(k,p[k].data)),k
 result=dict(status='ACTUAL_R33_F01_EXACT_COMPLEMENT_MODEL',source_result_sha256=pin,mask_sha256=res['mask_sha256'],model_sha256=hout.hexdigest(),bytes=dest.stat().st_size,base_sha256=c.PH,donor_sha256=c.FH,changed_layers=changed,changed_slots=res['changed_slots'],patched_tensors=len(patches),unchanged_tensors=766-len(patches),limits='Exact donor-row splice, not new quantization/training. All 766 tensor layout/payload verified. Quality and speed require actual G01/G02.')
 print('EXPORT',base.dump(O/'receipt.json',result),json.dumps(result),flush=True)
if __name__=='__main__':
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));assert len(sys.argv)==2;main(sys.argv[1])
