"""Actual full V projection conversion using native Q8_0 quantizer.
One static layout only; no full model file, no generation or evaluation."""
import ctypes as ct,hashlib,json,pathlib as P,sys,time
import numpy as np
from layout import plan
R=P.Path.home()/'.cache/mt-pruning'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def run():
 t=time.monotonic();F=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf';L=R/'r20-r1/build/bin/libggml-base.so.1.1.0'
 assert sha(F)=='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'
 assert sha(L)=='f5f23cb9ffd543a2b2571c6a038bf9d279f0a2eb8d0b0008d2e210406dad87bd'
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 reader=gguf.GGUFReader(F);tensors={t.name:t for t in reader.tensors};assert len(tensors)==766
 alignment=int(reader.alignment);assert alignment==32
 header=[{'name':x.name,'shape':[int(s) for s in x.shape],'type':int(x.tensor_type),'bytes':int(x.n_bytes)} for x in reader.tensors]
 layout=plan(header,alignment);selected=[x for x in layout['tensors'] if x['changed']];assert len(selected)==48
 lib=ct.CDLL(str(L));q=lib.ggml_quantize_chunk;q.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int64,ct.c_int64,ct.c_int64,ct.c_void_p];q.restype=ct.c_size_t
 rows=[]
 for r in selected:
  v=tensors[r['name']];src=v.data;assert int(v.tensor_type)==1
  x=np.ascontiguousarray(src,dtype=np.float32);assert x.ndim==2 and np.isfinite(x).all()
  nr,nc=x.shape;assert nc%32==0
  out=np.empty((nr,nc//32*34),dtype=np.uint8)
  n=q(8,x.ctypes.data,out.ctypes.data,0,nr,nc,None);assert n==out.nbytes==r['new_bytes']
  z=gguf.quants.dequantize(out,gguf.GGMLQuantizationType.Q8_0);assert z.shape==x.shape and np.isfinite(z).all()
  rel=float(np.linalg.norm(z-x)/max(np.linalg.norm(x),1e-30))
  rows.append(dict(name=r['name'],shape=[int(i) for i in v.shape],old_bytes=r['old_bytes'],new_bytes=n,source_f16_sha256=hashlib.sha256(src.tobytes()).hexdigest(),native_q8_sha256=hashlib.sha256(out.tobytes()).hexdigest(),relative_weight_l2=rel))
 # Same shape/type field count and tensor alignment. File prediction conditional
 # on preserving metadata encoding and no additional tensor/sidecar copies.
 data_offset=int(reader.data_offset)
 payload_before=layout['aligned_payload_before'];payload_after=layout['aligned_payload_after']
 old_size=F.stat().st_size;assert old_size>=data_offset and abs(old_size-data_offset-payload_before)<alignment
 projected=old_size-(payload_before-payload_after)
 return {'status':'ACTUAL_FULL_VALUE_PROJECTION_Q8_LAYOUT_CANDIDATE','model_sha256':sha(F),'native_quantizer_sha256':sha(L),'old_file_bytes':old_size,'data_offset':data_offset,'aligned_payload_before':payload_before,'aligned_payload_after':payload_after,'projected_same_metadata_file_bytes':projected,'projected_saving_bytes':old_size-projected,'changed_tensors':48,'untouched_tensor_count':718,'rows':rows,'mean_relative_weight_l2':sum(r['relative_weight_l2'] for r in rows)/len(rows),'max_relative_weight_l2':max(r['relative_weight_l2'] for r in rows),'layout':layout,'runtime_support_evidence':'EXP287 native Q8 slices and EXP291 actual native mixed Q8 attention load; exact current combined F11 layout/runtime not executed','full_model_written':False,'model_execution':'NOT_RUN','gpu_minutes':0,'wall_seconds':round(time.monotonic()-t,3),'limits':'Actual full 48 value projection quantization, not full GGUF export or quality/speed; Q/K/O, all routed tensors and all other bytes preserved by plan only. Exact final metadata and sidecar accounting required at X02.'}
if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False))
