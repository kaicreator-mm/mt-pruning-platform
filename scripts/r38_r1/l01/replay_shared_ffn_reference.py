"""Diagnostic CPU reference using real same-input native captures and immutable F16 weights.
No new training, model generation, kernel change, precision profile or qualification."""
import hashlib,json,pathlib as P,sys,time
import numpy as np
from build_native_state import sha,pin
R=P.Path.home()/'.cache/mt-pruning'
def run(S,O):
 t=time.monotonic()
 D=S/'paired-zero-tail-v1'
 pin(D/'result.json','3e599d1e2ae2193d13544278bda04335545d564e503c9642c058e7e587a1525e')
 prior=json.loads((D/'result.json').read_text())
 assert prior['observer_parity_all'] and len(prior['positions'])==6
 model=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf'
 pin(model,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'))
 import gguf
 reader=gguf.GGUFReader(model); tensors={t.name:t for t in reader.tensors}
 assert not any('clamp' in k for k in reader.fields)
 w={};meta={}
 for n,shape in [('up',(768,2048)),('gate',(768,2048)),('down',(2048,768))]:
  key='blk.47.ffn_'+n+'_shexp.weight';a=tensors[key]
  assert a.tensor_type.name=='F16'
  x=gguf.quants.dequantize(a.data,a.tensor_type).astype(np.float64)
  assert x.shape==shape and np.isfinite(x).all()
  w[n]=x;meta[n]={'name':key,'shape':list(shape),'storage':'F16','sha256':hashlib.sha256(a.data.tobytes()).hexdigest()}
  assert not any(k.startswith(key.removesuffix('.weight')+'.') and k!=key for k in tensors)
 def rel(x,y):return float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12))
 rows=[]
 for v in prior['positions']:
  pos=f"{v['row']}-{v['position']}";h={};native={}
  for a,arm in prior['arms'].items():
   for n,dst in [('ffn_norm-47',h),('ffn_shared_out-47',native)]:
    f=D/a/'trace'/pos/(n+'.f32');pin(f,arm['trace_hashes'][pos+'/'+n+'.f32'])
    x=np.fromfile(f,dtype='<f4').astype(np.float64);assert x.shape==(2048,) and np.isfinite(x).all()
    dst[a]=x
  x=h['original'];assert all(np.array_equal(x,v) for v in h.values())
  up=w['up']@x;gate=w['gate']@x
  z=up*gate/(1+np.exp(-np.clip(gate,-700,700)));ref=w['down']@z
  assert np.isfinite(ref).all()
  rows.append({'row':v['row'],'position':v['position'],'same_input_exact':True,'reference_relative_l2':{a:rel(ref,y) for a,y in native.items()},'loop_engram_output_exact':bool(np.array_equal(native['loop_zero'],native['engram_zero'])),'original_extension_relative_l2':rel(native['original'],native['loop_zero'])})
 O.write_text(json.dumps({'status':'ACTUAL_CAPTURED_INPUT_F64_SHARED_FFN_REFERENCE','source_result_sha256':sha(D/'result.json'),'model_sha256':sha(model),'weights':meta,'rows':rows,'wall_seconds':round(time.monotonic()-t,3),'scope':'Mathematical FP64 reference for actual F16 checkpoint and same captured input. Not native kernel replay, no repair, no gate waiver.','new_model_requests':0},indent=2,sort_keys=True)+'\n')
 print(json.dumps(rows),flush=True)
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
