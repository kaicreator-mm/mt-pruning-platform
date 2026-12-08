"""Bounded diagnostic, same production binaries and prior exact full panel.
No threshold changes, backend modifications, or generation. Observer parity mandatory."""
import hashlib,json,os,pathlib as P,subprocess,sys,time
import numpy as np
from build_native_state import sha,pin
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda'
def run(S,O):
 t0=time.monotonic();N=R/'r38-r1-n02-v1';L=R/'r38-r1-l01-native-v1'
 lp=L/'prospective-native-v1';np_=N/'prospective-native-v1'
 pin(lp/'result.json','01ecf2267cc19994973ffc115084a73f0a72609c206c2a70f7d87c305d8bba96')
 pin(np_/'result.json','759641db5534ff507f3fc9d62157cd4322a7d9ebcc8d3e313ffdfa270c8664b4')
 lr=json.loads((lp/'result.json').read_text());nr=json.loads((np_/'result.json').read_text())
 for d,r in [(lp,lr),(np_,nr)]:pin(d/'plan.json',r['plan_sha256'])
 panel=N/'prospective-panel';p=json.loads((panel/'plan.json').read_text())
 pin(panel/'plan.json','dd5fefba93c58dfa84f999b09d3ecbc572352b766560e1f9fe7e175208ff18ce');pin(panel/'inputs.txt',p['input_sha256'])
 chosen=[(0,227),(0,228),(1,184),(1,185),(2,243),(2,244)]
 assert all(j in p['rows'][i]['positions'] for i,j in chosen)
 model=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf';pin(model,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
 libs={'original':B/'libllama.so.1.1.0','loop_zero':L/'build/libllama.so.1.1.0','engram_zero':N/'native-build/libllama.so.1.1.0'}
 for a,h in zip(libs,['8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110','d4966833755243b395f29b77cffb2cb45813f92617dd6fc0d9de1cc0579b4e80','13f738d4664df07f41a8957d1f6471530de258233b306cc6122c83e87aff1e8e']):pin(libs[a],h)
 lplan=json.loads((lp/'plan.json').read_text());nplan=json.loads((np_/'plan.json').read_text())
 pin(lp/'zero.f32',lplan['derived_control_assets']['zero.f32'])
 for n,h in nplan['derived_control_assets']['zero'].items():pin(np_/'zero-assets'/n,h)
 O.mkdir(mode=0o700);exe=O/'witness';src=S/'paired_zero_boundary_observer.cpp'
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 cmd=[str(C/'bin/x86_64-conda-linux-gnu-g++'),'-std=c++17','-O2','-I'+str(R/'r28-flex/llama.cpp/include'),'-I'+str(R/'r28-flex/llama.cpp/ggml/include'),str(src),'-L'+str(B),'-lllama','-lggml','-lggml-cpu','-lggml-cuda','-lggml-base','-Wl,-rpath-link,'+str(B),str(C/'targets/x86_64-linux/lib/stubs/libcuda.so'),'-ldl','-o',str(exe)]
 subprocess.run(cmd,env=env,check=True,timeout=90)
 refs={'original':lr['arms']['original']['logit_hashes'],'loop_zero':lr['arms']['zero']['logit_hashes'],'engram_zero':nr['arms']['zero']['logit_hashes']}
 plan={'source_sha256':sha(src),'runner_sha256':sha(exe),'panel_sha256':sha(panel/'plan.json'),'prior_loop_result':sha(lp/'result.json'),'prior_engram_result':sha(np_/'result.json'),'model_sha256':sha(model),'libraries':{a:sha(v) for a,v in libs.items()},'positions':chosen,'capture':'L15-L47 physical layer outputs and module boundaries, token schedule only; repeated loop visits separate','observer_control':'all 325 prior logits SHA256 must match in every arm','new_free_generation_requests':0}
 (O/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
 result={'status':'PARTIAL_DIAGNOSTIC','plan_sha256':sha(O/'plan.json'),'arms':{},'positions':[],'technical_qualification':'HOLD_UNCHANGED','new_free_generation_requests':0}
 def save(): (O/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
 for a,lib in libs.items():
  e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE='loop' if a=='loop_zero' else 'off',MT_R32_FFN_LOOP_MODE='off',MT_R38_ENGRAM_MODE='on' if a=='engram_zero' else 'off',LD_LIBRARY_PATH=str(lib.parent)+':'+str(B)+':'+str(C/'lib'))
  for k in ('GGML_CUDA_DISABLE_FUSION','GGML_CUDA_CUBLAS_COMPUTE_TYPE','MT_R38_LOOP_SIDECAR','MT_R38_ENGRAM_ASSETS'):e.pop(k,None)
  if a=='loop_zero':e['MT_R38_LOOP_SIDECAR']=str(lp/'zero.f32')
  if a=='engram_zero':e['MT_R38_ENGRAM_ASSETS']=str(np_/'zero-assets')
  log=O/(a+'.log')
  with log.open('x') as f:
   proc=subprocess.run([str(exe),str(model),str(panel/'inputs.txt'),str(O/a),str(lib),'0'],env=e,stdout=f,stderr=subprocess.STDOUT,timeout=180)
  got={f.name:sha(f) for f in (O/a).glob('*.f32')}
  trace={str(f.relative_to(O/a/'trace')):sha(f) for f in (O/a/'trace').glob('*/*.f32')}
  result['arms'][a]={'exit':proc.returncode,'log_sha256':sha(log),'output_count':len(got),'observer_exact':got==refs[a],'different_outputs':sorted(k for k in set(got)|set(refs[a]) if got.get(k)!=refs[a].get(k)),'trace_hashes':trace}
  save()
  if proc.returncode!=0:return
 for i,j in chosen:
  folders={a:O/a/'trace'/f'{i}-{j}' for a in libs};keys={a:{f.stem for f in d.glob('*.f32')} for a,d in folders.items()}
  assert keys['original'] and all(keys['original']<=v for v in keys.values())
  row={'row':i,'position':j,'tensors':{}}
  for k in sorted(keys['original']):
   v={a:np.fromfile(d/(k+'.f32'),dtype='<f4').astype(np.float64) for a,d in folders.items()}
   assert all(x.shape==v['original'].shape and np.isfinite(x).all() for x in v.values())
   base=v['original'];row['tensors'][k]={a:{'exact':bool(np.array_equal(base,v[a])),'relative_l2':float(np.linalg.norm(base-v[a])/max(np.linalg.norm(base),1e-12))} for a in ('loop_zero','engram_zero')}
  row['module_boundaries']={}
  for a,k,b in [('engram_zero','r38_engram_out-15','l_out-14'),('loop_zero','block_loop_exit-51','l_out-18')]:
   if a=='loop_zero' and k in keys[a] and b in keys[a]:
    h=np.fromfile(folders[a]/(b+'.f32'),dtype='<f4');z=np.fromfile(folders[a]/(k+'.f32'),dtype='<f4')
    row['module_boundaries'][a]={'exact':bool(np.array_equal(h,z)),'comparison':'first pass L18 versus zero-gated loop exit'}
  row['extra_tensor_names']={a:sorted(v-keys['original']) for a,v in keys.items()}
  result['positions'].append(row)
 result['observer_parity_all']=all(v['observer_exact'] for v in result['arms'].values())
 result['status']='ACTUAL_PAIRED_OBSERVER_DIAGNOSTIC' if result['observer_parity_all'] else 'ACTUAL_OBSERVER_CONTROL_FAIL_DIAGNOSTIC_ONLY'
 result['wall_seconds']=round(time.monotonic()-t0,3);save();print(result['status'],flush=True)
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
