"""Six fixed technical configurations, no training or free generation."""
import pathlib as P,json,hashlib,subprocess,os,time,sys
R=P.Path.home()/'.cache/mt-pruning';S=R/'r38-r2-t01-wave2';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda';L=R/'r38-r1-l01-native-v1';N=R/'r38-r1-n02-v1';M=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf'
from parse_dispatch_trace import decode,disposition
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,str(p)
def run(O):
 assert not O.exists()
 pin(M,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170')
 panel=N/'prospective-panel';pin(panel/'plan.json','dd5fefba93c58dfa84f999b09d3ecbc572352b766560e1f9fe7e175208ff18ce');p=json.loads((panel/'plan.json').read_text());pin(panel/'inputs.txt',p['input_sha256'])
 oldcuda=B/'libggml-cuda.so.1.1.0';newcuda=S/'build-v1/libggml-cuda.so.1.1.0'
 pin(oldcuda,'a6f737ab6b63d7bb608ddc38517b72fc480801f7fedecbe4d607c78f656e956e')
 pin(newcuda,'99029b96dc9b75ab9b44b29b1c860c2b6cb623d7f7f3c0be81113f85cb774696')
 libs={'original':B/'libllama.so.1.1.0','loop_zero':L/'build/libllama.so.1.1.0','engram_zero':N/'native-build/libllama.so.1.1.0'}
 for k,h in zip(libs,['8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110','d4966833755243b395f29b77cffb2cb45813f92617dd6fc0d9de1cc0579b4e80','13f738d4664df07f41a8957d1f6471530de258233b306cc6122c83e87aff1e8e']):pin(libs[k],h)
 lplan=json.loads((L/'prospective-native-v1/plan.json').read_text());nplan=json.loads((N/'prospective-native-v1/plan.json').read_text())
 lzero=L/'prospective-native-v1/zero.f32';nz=N/'prospective-native-v1/zero-assets'
 pin(lzero,lplan['derived_control_assets']['zero.f32'])
 for k,h in nplan['derived_control_assets']['zero'].items():pin(nz/k,h)
 assert lplan['panel_sha256']==nplan['panel_sha256']==sha(panel/'plan.json')
 oldL=json.loads((L/'prospective-native-v1/result.json').read_text());oldN=json.loads((N/'prospective-native-v1/result.json').read_text())
 hist={'original':oldL['arms']['original']['logit_hashes'],'loop_zero':oldL['arms']['zero']['logit_hashes'],'engram_zero':oldN['arms']['zero']['logit_hashes']}
 assert hist['original']==oldN['arms']['original']['logit_hashes']
 assert all(len(v)==325 for v in hist.values())
 O.mkdir(mode=0o700)
 src=S/'dispatch_witness.cpp';pin(src,'183c6b87b612f1b2f5638633c93d26b086227711b0c54214ace0892d30ac1b65')
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 exe=O/'witness'
 cmd=[str(C/'bin/x86_64-conda-linux-gnu-g++'),'-std=c++17','-O2','-I'+str(R/'r28-flex/llama.cpp/include'),'-I'+str(R/'r28-flex/llama.cpp/ggml/include'),str(src),'-L'+str(B),'-lllama','-lggml','-lggml-cpu','-lggml-cuda','-lggml-base','-Wl,-rpath-link,'+str(B),str(C/'targets/x86_64-linux/lib/stubs/libcuda.so'),'-ldl','-o',str(exe)]
 subprocess.run(cmd,env=env,check=True,timeout=90)
 plan={'panel_sha256':sha(panel/'plan.json'),'input_sha256':p['input_sha256'],'model_sha256':sha(M),'backend_sha256':[sha(oldcuda),sha(newcuda)],'libraries':{k:sha(v) for k,v in libs.items()},'zero_assets':{'loop':sha(lzero),'engram':{k:sha(nz/k) for k in nplan['derived_control_assets']['zero']}},'historical_result_hashes':[sha(L/'prospective-native-v1/result.json'),sha(N/'prospective-native-v1/result.json')],'witness':sha(exe),'arms':[k+s for k in libs for s in ('','_observer')],'new_free_generation_requests':0,'new_updates':0}
 (O/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 res={'status':'ACTUAL_PARTIAL','plan_sha256':sha(O/'plan.json'),'arms':{},'route_status':'NOT_ESTABLISHED','new_free_generation_requests':0,'new_updates':0}
 def save():(O/'result.json').write_text(json.dumps(res,indent=2)+'\n')
 save()
 for k,lib in libs.items():
  for obs in (False,True):
   name=k+('_observer' if obs else '');cu=newcuda if obs else oldcuda
   e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE='loop' if k=='loop_zero' else 'off',MT_R32_FFN_LOOP_MODE='off',MT_R38_ENGRAM_MODE='on' if k=='engram_zero' else 'off',LD_LIBRARY_PATH=':'.join(map(str,[cu.parent,lib.parent,B,C/'lib'])) if obs else ':'.join(map(str,[lib.parent,B,C/'lib'])))
   # Observer directory contains only CUDA; original llama selection remains unchanged.
   for key in ('GGML_CUDA_DISABLE_FUSION','GGML_CUDA_CUBLAS_COMPUTE_TYPE','MT_R38_ENGRAM_ASSETS','MT_R38_LOOP_SIDECAR'):e.pop(key,None)
   if k=='loop_zero':e['MT_R38_LOOP_SIDECAR']=str(lzero)
   if k=='engram_zero':e['MT_R38_ENGRAM_ASSETS']=str(nz)
   t=time.monotonic();peak=0;log=O/(name+'.log')
   with log.open('x') as f:
    proc=subprocess.Popen([str(exe),str(M),str(panel/'inputs.txt'),str(O/name),str(lib),'0',str(cu)],env=e,stdout=f,stderr=subprocess.STDOUT)
    try:
     while proc.poll() is None:
      if time.monotonic()-t>150:raise RuntimeError('arm timeout')
      q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
      if q.returncode==0:peak=max(peak,int(q.stdout.strip().splitlines()[0]))
      time.sleep(.5)
    finally:
     if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
   files={f.name:sha(f) for f in (O/name).glob('*.f32')}
   a={'exit':proc.returncode,'peak_mib':peak,'seconds':time.monotonic()-t,'log_sha256':sha(log),'hashes':files,'historical_matches':sum(hist[k].get(n)==h for n,h in files.items()),'historical_exact':files==hist[k]}
   res['arms'][name]=a
   if obs:
    base=res['arms'][k]['hashes'];a['same_arm_matches']=sum(base.get(n)==h for n,h in files.items());a['same_arm_exact']=files==base and len(base)==325
    try:a['routes']=decode(log.read_text().splitlines());a['route_status']=disposition(files,base,a['routes'])
    except Exception as ex:a['route_status']='HOLD_TRACE_PARSE';a['trace_error']=repr(ex)
   save();print('ARM',name,proc.returncode,len(files),a['historical_matches'],a.get('same_arm_matches'),a.get('route_status'),flush=True)
   if proc.returncode!=0 or set(files)!=set(hist[k]) or not 0<peak<=16384:
    res['status']='HOLD_INCOMPLETE_OR_RESOURCE';save();return
 res['status']='ACTUAL_SIX_CONFIGURATIONS_MEASURED'
 res['route_status']='ACTUAL_HOST_DISPATCH_ROUTE_OBSERVED' if all(res['arms'][k+'_observer']['route_status']=='ACTUAL_HOST_DISPATCH_ROUTE_OBSERVED' and res['arms'][k]['historical_exact'] for k in libs) else 'HOLD_OBSERVER_OR_TRACE'
 save()
if __name__=='__main__':run(P.Path(sys.argv[1]))
