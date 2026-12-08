"""One model-level targeted precision candidate; no free generation or gate changes."""
import json,os,pathlib as P,subprocess,sys,time
import numpy as np
from build_native_state import sha,pin
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda'
def run(S,O):
 t0=time.monotonic();D=S/'witness';p=json.loads((D/'plan.json').read_text());prior=json.loads((D/'result.json').read_text())
 assert not prior['gates']['cache'];pin(D/'witness',p['runner_sha256']);pin(D/'inputs.txt',p['inputs_sha256'])
 original=B/'libllama.so.1.1.0';pin(original,p['original_sha256'])
 model=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf';pin(model,p['model_sha256'])
 lib=S/'attn-f32-build/libllama.so.1.1.0';pin(lib,'01aa250d85adf6494a1c1d0b86639eb10d741cc6c8d69fcb4571acd0aa66d34c')
 O.mkdir(mode=0o700)
 plan={'model_sha256':sha(model),'prior_result_sha256':sha(D/'result.json'),'runner_sha256':sha(D/'witness'),'inputs_sha256':sha(D/'inputs.txt'),'original_lib_sha256':sha(original),'candidate_lib_sha256':sha(lib),'isolated_probe_result_sha256':sha(S/'f16-probe/result.json'),'arms':['off','on'],'precision':'Q/K/V/O F16 projection ops only, GGML_PREC_F32; original cache and routing preserved','absolute_rel_l2_limit':.02,'off_matched_schedule':'BIT_EXACT','reset_rewind':'BIT_EXACT','scope':'two prior admitted fit sequences, full original48 model, no Loop or Engram extension, no performance qualification or held evaluation'}
 (O/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
 def cmp(a,b):
  x=a.astype(np.float64);y=b.astype(np.float64);return {'relative_l2':float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)),'max_abs':float(np.max(np.abs(x-y))),'bit_exact':bool(a.tobytes()==b.tobytes()),'argmax_equal':bool(x.argmax()==y.argmax())}
 out={}
 for mode in plan['arms']:
  e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE='off',MT_R32_FFN_LOOP_MODE='off',MT_R38_F16_ATTN_F32=mode,LD_LIBRARY_PATH=str(lib.parent)+':'+str(B)+':'+str(C/'lib'))
  for k in ('GGML_CUDA_CUBLAS_COMPUTE_TYPE','GGML_CUDA_DISABLE_FUSION','MT_R38_ENGRAM_MODE','MT_R38_LOOP_SIDECAR'):e.pop(k,None)
  t=time.monotonic();peak=0;log=O/(mode+'.log')
  with log.open('x') as f:
   proc=subprocess.Popen([str(D/'witness'),str(model),str(D/'inputs.txt'),str(O/mode),str(lib),'0'],env=e,stdout=f,stderr=subprocess.STDOUT)
   try:
    while proc.poll() is None:
     assert time.monotonic()-t<150
     q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
     if q.returncode==0:peak=max(peak,int(q.stdout.strip().splitlines()[0]))
     time.sleep(.5)
   finally:
    if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
  r={'exit':proc.returncode,'seconds':round(time.monotonic()-t,3),'peak_sampled_mib':peak,'log_sha256':sha(log),'rows':[]}
  if proc.returncode==0:
   for i in range(2):
    v={};ref={}
    for k in ('chunk','token','rewind','reset'):
     f=O/mode/f'{i}-{k}.f32';v[k]=np.fromfile(f,dtype='<f4');assert v[k].shape==(120832,) and np.isfinite(v[k]).all()
     a=D/'original'/f.name;pin(a,prior['runs']['original']['logits_hashes'][a.name]);ref[k]=np.fromfile(a,dtype='<f4')
    r['rows'].append({'row':i,'chunk_token':cmp(v['chunk'],v['token']),'token_rewind':cmp(v['token'],v['rewind']),'chunk_reset':cmp(v['chunk'],v['reset']),'against_original':{k:cmp(ref[k],z) for k,z in v.items()},'logit_hashes':{k:sha(O/mode/f'{i}-{k}.f32') for k in v}})
  out[mode]=r;print('ARM',mode,r['exit'],r['seconds'],flush=True)
 gates={'off_exact':out['off']['exit']==0 and all(a['bit_exact'] for r in out['off']['rows'] for a in r['against_original'].values()),'candidate_absolute':out['on']['exit']==0 and all(r['chunk_token']['relative_l2']<=.02 for r in out['on']['rows']),'candidate_reset_rewind':out['on']['exit']==0 and all(r['token_rewind']['bit_exact'] and r['chunk_reset']['bit_exact'] for r in out['on']['rows']),'candidate_memory':0<out['on']['peak_sampled_mib']<=16384}
 result={'status':'ACTUAL_TARGETED_F32_PROJECTION_MODEL_WITNESS','plan_sha256':sha(O/'plan.json'),'gates':gates,'arms':out,'original_cache_gate_waived':False,'new_generation_requests':0,'model_quality':'NOT_RUN','extension_parity':'NOT_RUN','wall_seconds':round(time.monotonic()-t0,3)}
 (O/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print('RESULT',json.dumps(gates),flush=True)
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
