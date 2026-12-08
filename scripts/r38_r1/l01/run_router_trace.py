"""One actual original-runtime observer experiment, no kernel changes."""
import json,os,pathlib as P,subprocess,sys,time
import numpy as np
from build_native_state import sha,pin
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda'
def run(S,O):
 old=S/'witness';plan=json.loads((old/'plan.json').read_text());prior=json.loads((old/'result.json').read_text())
 model=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf';original=B/'libllama.so.1.1.0'
 pin(model,plan['model_sha256']);pin(original,plan['original_sha256']);pin(old/'inputs.txt',plan['inputs_sha256'])
 O.mkdir(mode=0o700);src=S/'router_trace_witness.cpp';exe=O/'observer'
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 cmd=[str(C/'bin/x86_64-conda-linux-gnu-g++'),'-std=c++17','-O2','-I'+str(R/'r28-flex/llama.cpp/include'),'-I'+str(R/'r28-flex/llama.cpp/ggml/include'),str(src),'-L'+str(B),'-lllama','-lggml','-lggml-cpu','-lggml-cuda','-lggml-base','-Wl,-rpath-link,'+str(B),str(C/'targets/x86_64-linux/lib/stubs/libcuda.so'),'-ldl','-o',str(exe)]
 subprocess.run(cmd,env=env,check=True,timeout=90)
 spec={'model_sha256':sha(model),'library_sha256':sha(original),'inputs_sha256':sha(old/'inputs.txt'),'prior_result_sha256':sha(old/'result.json'),'source_sha256':sha(src),'runner_sha256':sha(exe),'scope':'Actual native Top8 slots L9/L16/L46, chosen based on previous observed amplification; same final position, exact original no-observer control','observer_gate':'bit exact both schedules/directions; if not, diagnosis only and no attribution to production kernels','original_absolute_cache_limit':.02}
 (O/'plan.json').write_text(json.dumps(spec,indent=2,sort_keys=True)+'\n')
 e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE='off',MT_R32_FFN_LOOP_MODE='off',LD_LIBRARY_PATH=str(B)+':'+str(C/'lib'))
 for k in ['MT_R38_ENGRAM_MODE','MT_R38_ENGRAM_ASSETS','GGML_CUDA_DISABLE_FUSION','GGML_CUDA_CUBLAS_COMPUTE_TYPE']:e.pop(k,None)
 t=time.monotonic();peak=0;log=O/'trace.log'
 with log.open('x') as f:
  p=subprocess.Popen([str(exe),str(model),str(old/'inputs.txt'),str(O/'raw'),str(original)],env=e,stdout=f,stderr=subprocess.STDOUT)
  try:
   while p.poll() is None:
    assert time.monotonic()-t<150
    q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
    if q.returncode==0:peak=max(peak,int(q.stdout.strip().splitlines()[0]))
    time.sleep(.5)
  finally:
   if p.poll() is None:p.terminate();p.wait(timeout=15)
 result={'status':'ACTUAL_ROUTER_SLOT_OBSERVER_RUN','exit':p.returncode,'peak_sampled_mib':peak,'wall_seconds':round(time.monotonic()-t,3),'log_sha256':sha(log),'plan_sha256':sha(O/'plan.json'),'rows':[],'new_free_generation_requests':0,'original_gate_waived':False}
 def compare(a,b):
  x=a.astype(np.float64);y=b.astype(np.float64);assert a.shape==b.shape and np.isfinite(x).all() and np.isfinite(y).all()
  return {'relative_l2':float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)),'max_abs':float(np.max(np.abs(x-y))),'bit_exact':bool(a.tobytes()==b.tobytes())}
 if p.returncode==0:
  order={'ffn_moe_topk':0}
  for i in range(2):
   f={k:O/'raw'/f'{i}-{k}' for k in ('chunk','token')}
   hs={k:{x.stem:sha(x) for x in v.glob('*.f32')} for k,v in f.items()}
   common=set(hs['chunk'])&set(hs['token']);assert common=={'logits','ffn_moe_topk-9','ffn_moe_topk-16','ffn_moe_topk-46'},sorted(common)
   control={}
   for k in f:
    orig=old/'original'/f'{i}-{k}.f32';pin(orig,prior['runs']['original']['logits_hashes'][orig.name])
    control[k]=compare(np.fromfile(orig,dtype='<f4'),np.fromfile(f[k]/'logits.f32',dtype='<f4'))
   names=sorted(common-{'logits'},key=lambda n:(int(n.rsplit('-',1)[1]),order[n.rsplit('-',1)[0]]))
   traces={}
   for n in names:
    v={k:np.fromfile(f[k]/(n+'.f32'),dtype='<f4').astype(int).tolist() for k in f}
    a,b=set(v['chunk']),set(v['token']);assert len(a)==len(b)==8 and all(0<=j<64 for j in a|b)
    traces[n]={'slots':v,'common':len(a&b),'chunk_only':sorted(a-b),'token_only':sorted(b-a)}
   result['rows'].append({'row':i,'observer_control':control,'trace_count':len(names),'all_hashes':hs,'route_comparisons':traces,'observed_logits_chunk_token':compare(np.fromfile(f['chunk']/'logits.f32',dtype='<f4'),np.fromfile(f['token']/'logits.f32',dtype='<f4'))})
 result['observer_preserves_production']=p.returncode==0 and all(c['bit_exact'] for row in result['rows'] for c in row['observer_control'].values())
 result['causal_attribution']='DIAGNOSTIC_ONLY' if not result['observer_preserves_production'] else 'MATCHED_OBSERVER_CONTROL_PASS_DIAGNOSTIC_NOT_REPAIR'
 (O/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 print('RESULT',p.returncode,result['observer_preserves_production'],[(r['row'],r['trace_count'],r['route_comparisons'],r['observer_control']) for r in result['rows']],flush=True)
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
