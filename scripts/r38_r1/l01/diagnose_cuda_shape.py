"""Bounded original-kernel shape diagnosis: two single-factor toggles.
Do not change the frozen absolute <= .02 gate, no new model or generation.
"""
import json,os,pathlib as P,subprocess,sys,time
import numpy as np
from build_native_state import sha,pin
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda'
def run(S,O):
 old=S/'witness';plan=json.loads((old/'plan.json').read_text())
 prior=json.loads((old/'result.json').read_text())
 assert prior['status']=='ACTUAL_NATIVE_TECHNICAL_WITNESS_NEGATIVE' and not prior['gates']['cache']
 pin(old/'witness',plan['runner_sha256']);pin(old/'inputs.txt',plan['inputs_sha256'])
 original=B/'libllama.so.1.1.0';pin(original,plan['original_sha256'])
 model=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf';pin(model,plan['model_sha256'])
 O.mkdir(mode=0o700)
 variants={'no_fusion':{'GGML_CUDA_DISABLE_FUSION':'1'},'cublas_f32':{'GGML_CUDA_CUBLAS_COMPUTE_TYPE':'f32'}}
 p={'status':'FROZEN_TWO_SINGLE_FACTOR_DIAGNOSTIC','variants':variants,'prior_plan_sha256':sha(old/'plan.json'),'prior_result_sha256':sha(old/'result.json'),'absolute_rel_l2_limit':.02,'no_training_or_generation':True,'scope':'same original runtime/input, isolate each existing supported CUDA switch separately; not a replacement runtime qualification'}
 (O/'plan.json').write_text(json.dumps(p,indent=2,sort_keys=True)+'\n')
 def cmp(a,b):
  x=a.astype(np.float64);y=b.astype(np.float64)
  return {'relative_l2':float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)),'argmax_equal':bool(x.argmax()==y.argmax()),'bit_exact':bool(a.tobytes()==b.tobytes())}
 results={}
 for name,delta in variants.items():
  e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE='off',MT_R32_FFN_LOOP_MODE='off',LD_LIBRARY_PATH=str(B)+':'+str(C/'lib'))
  for k in ['MT_R38_LOOP_SIDECAR','GGML_CUDA_DISABLE_FUSION','GGML_CUDA_CUBLAS_COMPUTE_TYPE']:e.pop(k,None)
  e.update(delta);t=time.monotonic();peak=0;log=O/(name+'.log')
  with log.open('x') as f:
   proc=subprocess.Popen([str(old/'witness'),str(model),str(old/'inputs.txt'),str(O/name),str(original),'0'],env=e,stdout=f,stderr=subprocess.STDOUT)
   try:
    while proc.poll() is None:
     assert time.monotonic()-t<150
     q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
     if q.returncode==0:peak=max(peak,int(q.stdout.strip().splitlines()[0]))
     time.sleep(.5)
   finally:
    if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
  result={'exit':proc.returncode,'peak_sampled_mib':peak,'seconds':round(time.monotonic()-t,3),'log_sha256':sha(log),'rows':[]}
  if proc.returncode==0:
   hashes={}
   for i in range(2):
    a={}
    for k in ('chunk','token','rewind','reset'):
     f=O/name/f'{i}-{k}.f32';hashes[f.name]=sha(f);a[k]=np.fromfile(f,dtype='<f4');assert a[k].shape==(120832,) and np.isfinite(a[k]).all()
    result['rows'].append({'row':i,'chunk_token':cmp(a['chunk'],a['token']),'token_rewind':cmp(a['token'],a['rewind']),'chunk_reset':cmp(a['chunk'],a['reset'])})
   result['logit_hashes']=hashes
   result['absolute_cache_gate']=all(r['chunk_token']['relative_l2']<=.02 and r['token_rewind']['relative_l2']<=.02 and r['chunk_reset']['bit_exact'] for r in result['rows'])
  else:result['absolute_cache_gate']=False
  results[name]=result
  print(name,json.dumps(result),flush=True)
 x={'status':'ACTUAL_ORIGINAL_KERNEL_SHAPE_DIAGNOSTIC','plan_sha256':sha(O/'plan.json'),'original_cache_gap':[r['chunk_token']['relative_l2'] for r in prior['cache']['original']],'results':results,'new_free_generation_requests':0,'qualification':'NOT_ESTABLISHED'}
 (O/'result.json').write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
