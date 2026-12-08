"""Exact source-host isolated native matmul; no model inference or candidate."""
import json,os,pathlib as P,subprocess,sys,time
import numpy as np
from build_native_state import sha,pin
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda'
def run(S,O):
 t=time.monotonic();D=S/'attention-trace';a=json.loads((D/'result.json').read_text())
 pin(D/'result.json','12d814057ec99edffb8fa702f9455ad4f705c53bd290a0087f79eb2ca88f6bc1')
 assert a['observer_preserves_production']
 model=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf';pin(model,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
 O.mkdir(mode=0o700);inp=O/'input';inp.mkdir(mode=0o700)
 # Both rows share final normalized input; verify all four hashes and equality.
 xs=[]
 for row in a['rows']:
  for arm in ('chunk','token'):
   f=D/'raw'/f"{row['row']}-{arm}"/'attn_norm-0.f32';pin(f,row['all_hashes'][arm]['attn_norm-0']);xs.append(f.read_bytes())
 assert len(set(xs))==1 and len(xs[0])==8192
 (inp/'x.f32').write_bytes(xs[0]);x=np.frombuffer(xs[0],dtype='<f4').astype(np.float64)
 sys.path.insert(0,str(R/'r28-flex/llama.cpp/gguf-py'));import gguf
 w={t.name:t for t in gguf.GGUFReader(model).tensors};refs={}
 for k in ('q','k','v'):
  a0=w[f'blk.0.attn_{k}.weight'];assert a0.tensor_type==gguf.GGMLQuantizationType.F16
  raw=a0.data.tobytes();(inp/(k+'.f16')).write_bytes(raw)
  refs[k]=np.frombuffer(raw,dtype='<f2').reshape(-1,2048).astype(np.float64)@x
 src=S/'f16_projection_probe.cpp';exe=O/'probe'
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 cmd=[str(C/'bin/x86_64-conda-linux-gnu-g++'),'-std=c++17','-O2','-I'+str(R/'r28-flex/llama.cpp/ggml/include'),str(src),'-L'+str(B),'-lggml','-lggml-base','-lggml-cpu','-lggml-cuda','-Wl,-rpath-link,'+str(B),str(C/'targets/x86_64-linux/lib/stubs/libcuda.so'),'-o',str(exe)]
 subprocess.run(cmd,env=env,check=True,timeout=90)
 plan={'model_sha256':sha(model),'trace_result_sha256':sha(D/'result.json'),'inputs':{p.name:sha(p) for p in inp.iterdir()},'source_sha256':sha(src),'runner_sha256':sha(exe),'backend_sha256':sha(B/'libggml-cuda.so'),'shapes':[1,25,29],'modes':['default','f32_acc','f32_weight','padded32'],'scope':'One observed activation (same all4), exact F16 Q/K/V, native GGML isolated matrix graph. F32 weight conversion and padding are diagnostic not deployment. Compare default to actual native trace and FP64 reference; no gate waiver.'}
 (O/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
 e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LD_LIBRARY_PATH=str(B)+':'+str(C/'lib'))
 for k in ('GGML_CUDA_CUBLAS_COMPUTE_TYPE','GGML_CUDA_DISABLE_FUSION'):e.pop(k,None)
 with (O/'probe.log').open('x') as f:subprocess.run([str(exe),str(inp),str(O/'raw')],env=e,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=90)
 def cmp(x,y):
  x=x.astype(np.float64);y=y.astype(np.float64);return {'relative_l2':float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)),'max_abs':float(np.max(np.abs(x-y))),'bit_exact':bool(np.array_equal(x,y))}
 rows={}
 for k in ('q','k','v'):
  rows[k]={}
  for mode in plan['modes']:
   v={n:np.fromfile(O/'raw'/f'{k}-{mode}-{n}.f32',dtype='<f4') for n in plan['shapes']}
   assert all(z.shape==refs[k].shape and np.isfinite(z).all() for z in v.values())
   r={'shape_vs_1':{str(n):cmp(v[1],v[n]) for n in (25,29)},'fp64_reference':{str(n):cmp(refs[k],z) for n,z in v.items()},'hashes':{str(n):sha(O/'raw'/f'{k}-{mode}-{n}.f32') for n in v}}
   if mode=='default':
    r['actual_trace_match']={}
    for i,n in ((0,29),(1,25)):
     for arm,b in [('token',1),('chunk',n)]:
      name=k.upper()+'cur-0';f=D/'raw'/f'{i}-{arm}'/(name+'.f32');pin(f,a['rows'][i]['all_hashes'][arm][name]);r['actual_trace_match'][f'{i}-{arm}']=cmp(np.fromfile(f,dtype='<f4'),v[b])
   rows[k][mode]=r
 result={'status':'ACTUAL_ISOLATED_F16_PROJECTION_REPLAY','plan_sha256':sha(O/'plan.json'),'rows':rows,'log_sha256':sha(O/'probe.log'),'wall_seconds':round(time.monotonic()-t,3),'new_generation':0,'model_repair':'NOT_ESTABLISHED'}
 (O/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps({k:{m:r['shape_vs_1'] for m,r in v.items()} for k,v in rows.items()}),flush=True)
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
