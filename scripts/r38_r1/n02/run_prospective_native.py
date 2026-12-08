"""Prospective full-position native witness. Actual trained asset, no generation."""
import hashlib,json,os,pathlib as P,subprocess,sys,time
import numpy as np
from build_native_engram import sha,pin
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda'
def run(S,O):
 t0=time.monotonic();panel=S/'prospective-panel';p=json.loads((panel/'plan.json').read_text())
 assert p['status']=='FROZEN_PROSPECTIVE_PANEL_NO_OUTPUT';pin(panel/'inputs.txt',p['input_sha256'])
 trained=S/'trained-v2-final';m=json.loads((trained/'manifest.json').read_text());assert m['updates']==2
 for n,a in m['assets'].items():pin(trained/n,a['sha256']);assert (trained/n).stat().st_size==a['bytes']
 model=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf';pin(model,m['base_sha256'])
 orig=B/'libllama.so.1.1.0';pin(orig,'8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110')
 lib=S/'native-build/libllama.so.1.1.0';pin(lib,'13f738d4664df07f41a8957d1f6471530de258233b306cc6122c83e87aff1e8e')
 O.mkdir(mode=0o700);assets={}
 for mode in ('zero','reject'):
  a=O/(mode+'-assets');a.mkdir(mode=0o700)
  (a/'table.f16').symlink_to(trained/'table.f16')
  w=np.fromfile(trained/'projection.f32',dtype='<f4');assert w.shape==(542721,)
  if mode=='zero':w[-2049:]=0
  (a/'projection.f32').write_bytes(w.tobytes())
  lines=(trained/'support.txt').read_text().splitlines();na=int(lines[0])
  if mode=='reject':lines=lines[:na+1]+['0']
  (a/'support.txt').write_text('\n'.join(lines)+'\n')
  assets[mode]={x.name:sha(x) for x in a.iterdir()}
 exe=O/'witness';src=S/'prospective_native_witness.cpp'
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 cmd=[str(C/'bin/x86_64-conda-linux-gnu-g++'),'-std=c++17','-O2','-I'+str(R/'r28-flex/llama.cpp/include'),'-I'+str(R/'r28-flex/llama.cpp/ggml/include'),str(src),'-L'+str(B),'-lllama','-lggml','-lggml-cpu','-lggml-cuda','-lggml-base','-Wl,-rpath-link,'+str(B),str(C/'targets/x86_64-linux/lib/stubs/libcuda.so'),'-ldl','-o',str(exe)]
 subprocess.run(cmd,env=env,check=True,timeout=90)
 plan={'panel_sha256':sha(panel/'plan.json'),'input_sha256':p['input_sha256'],'trained_manifest_sha256':sha(trained/'manifest.json'),'model_sha256':sha(model),'original_library_sha256':sha(orig),'engram_library_sha256':sha(lib),'runner_sha256':sha(exe),'source_sha256':sha(src),'derived_control_assets':assets,'arms':['original','off','zero','reject','trained'],'threshold':.002,'absolute_diagnostic':.02,'positions':[{k:r[k] for k in ('group','direction','positions','rewind_positions')} for r in p['rows']],'limitations':'Full-position native model controls and actual trained reload only. Exact actual per-position index/mask and local residual bridge still separate, no automatic qualification.'}
 (O/'plan.json').write_text(json.dumps(plan,indent=2,sort_keys=True)+'\n')
 result={'status':'ACTUAL_PROSPECTIVE_NATIVE_ENGRAM_PARTIAL','plan_sha256':sha(O/'plan.json'),'arms':{},'rows':[],'new_free_generation_requests':0,'local_bridge':'NOT_RUN','actual_per_position_index_mask':'NOT_RUN','technical_qualification':'NOT_ESTABLISHED'}
 def write(): (O/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
 for name,library,mode in [('original',orig,'off'),('off',lib,'off'),('zero',lib,'on'),('reject',lib,'on'),('trained',lib,'on')]:
  e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE='off',MT_R32_FFN_LOOP_MODE='off',MT_R38_ENGRAM_MODE=mode,LD_LIBRARY_PATH=str(library.parent)+':'+str(B)+':'+str(C/'lib'))
  for key in ('GGML_CUDA_DISABLE_FUSION','GGML_CUDA_CUBLAS_COMPUTE_TYPE','MT_R38_ENGRAM_ASSETS','MT_R38_LOOP_SIDECAR'):e.pop(key,None)
  if mode=='on':e['MT_R38_ENGRAM_ASSETS']=str(trained if name=='trained' else O/(name+'-assets'))
  t=time.monotonic();peak=0;log=O/(name+'.log')
  with log.open('x') as f:
   proc=subprocess.Popen([str(exe),str(model),str(panel/'inputs.txt'),str(O/name),str(library),'1' if name=='trained' else '0'],env=e,stdout=f,stderr=subprocess.STDOUT)
   try:
    while proc.poll() is None:
     if time.monotonic()-t>150:raise RuntimeError('arm timeout')
     q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
     if q.returncode==0:peak=max(peak,int(q.stdout.strip().splitlines()[0]))
     time.sleep(.5)
   finally:
    if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
  expected={f'{i}-{s}-{j}.f32' for i,r in enumerate(p['rows']) for s in ('chunk','token','reset') for j in r['positions']}|{f'{i}-rewind-{j}.f32' for i,r in enumerate(p['rows']) for j in r['rewind_positions']}
  if name=='trained':expected.add('4-context-2047.f32')
  files={f.name:sha(f) for f in (O/name).glob('*.f32')}
  result['arms'][name]={'exit':proc.returncode,'sampled_peak_mib':peak,'wall_seconds':round(time.monotonic()-t,3),'log_sha256':sha(log),'complete':set(files)==expected,'logit_hashes':files}
  write();print('ARM',name,proc.returncode,len(files),peak,flush=True)
  if proc.returncode!=0 or set(files)!=expected:return
 def arr(n,i,s,j):
  a=np.fromfile(O/n/f'{i}-{s}-{j}.f32',dtype='<f4')
  assert a.shape==(120832,) and np.isfinite(a).all();return a.astype(np.float64)
 def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12))
 gates={'off_exact':True,'zero_bounded':True,'reject_bounded':True,'cache_exact':True,'memory':all(0<x['sampled_peak_mib']<=16384 for x in result['arms'].values()),'trained_context2048':True}
 effects={d:0. for d in ('my-zh','zh-my')}
 for i,row in enumerate(p['rows']):
  for j in row['positions']:
   bc,bt=arr('original',i,'chunk',j),arr('original',i,'token',j)
   z={'row':i,'position':j,'direction':row['direction'],'baseline_absolute':rel(bc,bt),'zero':{},'reject':{}}
   for s,b in [('chunk',bc),('token',bt)]:
    off=arr('off',i,s,j);gates['off_exact'] &= bool(np.array_equal(b,off))
    effects[row['direction']]=max(effects[row['direction']],rel(arr('zero',i,s,j),arr('trained',i,s,j)))
   for mode in ('zero','reject'):
    ec,et=arr(mode,i,'chunk',j),arr(mode,i,'token',j)
    ac,at=rel(bc,ec),rel(bt,et);dd=float(np.linalg.norm((ec-et)-(bc-bt))/max(np.linalg.norm(bc),np.linalg.norm(bt),1e-12))
    eq=bool(bc.argmax()==ec.argmax() and bt.argmax()==et.argmax())
    ok=ac<=.002 and at<=.002 and dd<=.002 and eq
    if min(np.linalg.norm(bc),np.linalg.norm(bt))<1e-12:ok &= bool(np.array_equal(bc,ec) and np.array_equal(bt,et))
    z[mode]={'A_chunk':ac,'A_token':at,'D':dd,'argmax_equal':eq,'extension_absolute':rel(ec,et),'pass':bool(ok)}
    gates[mode+'_bounded'] &= bool(ok)
   for n in plan['arms']:
    gates['cache_exact'] &= bool(np.array_equal(arr(n,i,'chunk',j),arr(n,i,'reset',j)))
    if j in row['rewind_positions']:gates['cache_exact'] &= bool(np.array_equal(arr(n,i,'token',j),arr(n,i,'rewind',j)))
   result['rows'].append(z)
 result['gates']=gates;result['trained_effect_relative_l2_max']=effects
 result['status']='ACTUAL_PROSPECTIVE_NATIVE_ENGRAM_OUTPUT_GATES_MEASURED'
 result['wall_seconds']=round(time.monotonic()-t0,3);write()
 print('RESULT',gates,effects,flush=True)
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
