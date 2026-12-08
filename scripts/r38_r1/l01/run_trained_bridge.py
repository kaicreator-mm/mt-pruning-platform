"""Observation-only native build and real learned residual check.
Exact previous full native outputs remain the mandatory observer control."""
import hashlib,json,os,pathlib as P,subprocess,sys,time
import numpy as np
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):assert sha(p)==h,(str(p),h)
def write(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def build(S,O,k,prior):
 old=S/('native-build' if k=='n02' else 'build')
 bp=json.loads((old/'plan.json').read_text())
 orig_hash={'n02':'13f738d4664df07f41a8957d1f6471530de258233b306cc6122c83e87aff1e8e','l01':'d4966833755243b395f29b77cffb2cb45813f92617dd6fc0d9de1cc0579b4e80'}[k]
 pin(old/'libllama.so.1.1.0',orig_hash)
 pin(B/'libllama.so.1.1.0','8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110')
 O.mkdir(mode=0o700)
 header='native_memory.hpp' if k=='n02' else 'native_state_input.hpp'
 (O/header).write_bytes((S/('bridge_'+header)).read_bytes())
 if k=='n02':(O/'native_hash.hpp').write_bytes((old/'native_hash.hpp').read_bytes())
 pin(old/'hy-v3.cpp',bp.get('patched_source_sha256',bp.get('patched_source')))
 (O/'hy-v3.cpp').write_bytes((old/'hy-v3.cpp').read_bytes())
 unity='unity.cpp' if k=='n02' else 'unity_4_cxx.cxx'
 u=(old/unity).read_text();assert u.count(str(old/'hy-v3.cpp'))==1
 (O/unity).write_text(u.replace(str(old/'hy-v3.cpp'),str(O/'hy-v3.cpp')))
 cmd=[x.replace(str(old),str(O)) for x in bp['compile']]
 link=[x.replace(str(old),str(O)) for x in bp['link']]
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 cwd=R/'r28-flex/build'
 plan={'module':k,'prior_library_sha256':orig_hash,'prior_build_plan_sha256':sha(old/'plan.json'),'header_sha256':sha(O/header),'graph_sha256':sha(O/'hy-v3.cpp'),'compile':cmd,'link':link,'scope':'observation only: name pre-add residual and record actual Engram gathered indices, no math change'}
 write(O/'build-plan.json',plan)
 with (O/'build.log').open('x') as f:
  subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)
  subprocess.run(link,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
 lib=O/'libllama.so.1.1.0'
 for n in ('libllama.so','libllama.so.1'):(O/n).symlink_to(lib.name)
 pin(old/'libllama.so.1.1.0',orig_hash)
 write(O/'build-result.json',{'library_sha256':sha(lib),'prior_library_unchanged':True,'plan_sha256':sha(O/'build-plan.json')})
 return lib
def run(S,O,k):
 t=time.monotonic();prior=S/'prospective-native-v1';p0=json.loads((prior/'plan.json').read_text());r0=json.loads((prior/'result.json').read_text())
 pin(prior/'result.json',{'n02':'759641db5534ff507f3fc9d62157cd4322a7d9ebcc8d3e313ffdfa270c8664b4','l01':'01ecf2267cc19994973ffc115084a73f0a72609c206c2a70f7d87c305d8bba96'}[k]);pin(prior/'plan.json',r0['plan_sha256'])
 panel=R/'r38-r1-n02-v1/prospective-panel';pin(panel/'plan.json',p0['panel_sha256']);p=json.loads((panel/'plan.json').read_text());pin(panel/'inputs.txt',p['input_sha256'])
 trained=S/'trained-v2-final' if k=='n02' else R/'r38-r1-l01-packed-v1/trained-v2'
 pin(trained/'manifest.json',p0['trained_manifest_sha256']);m=json.loads((trained/'manifest.json').read_text())
 for n,a in m['assets'].items():pin(trained/n,a['sha256']);assert (trained/n).stat().st_size==a['bytes']
 model=R/'r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf';pin(model,m['base_sha256'])
 O.mkdir(mode=0o700);lib=build(S,O/'build',k,prior)
 src=S/'trained_bridge_witness.cpp';exe=O/'witness'
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 cmd=[str(C/'bin/x86_64-conda-linux-gnu-g++'),'-std=c++17','-O2','-I'+str(R/'r28-flex/llama.cpp/include'),'-I'+str(R/'r28-flex/llama.cpp/ggml/include'),str(src),'-L'+str(B),'-lllama','-lggml','-lggml-cpu','-lggml-cuda','-lggml-base','-Wl,-rpath-link,'+str(B),str(C/'targets/x86_64-linux/lib/stubs/libcuda.so'),'-ldl','-o',str(exe)]
 subprocess.run(cmd,env=env,check=True,timeout=90)
 plan={'module':k,'panel_sha256':sha(panel/'plan.json'),'input_sha256':p['input_sha256'],'prior_result_sha256':sha(prior/'result.json'),'trained_manifest_sha256':sha(trained/'manifest.json'),'runner_sha256':sha(exe),'source_sha256':sha(src),'library_sha256':sha(lib),'positions':[{a:r[a] for a in ('group','direction','positions')} for r in p['rows']],'arms':['trained','zero','reject'] if k=='n02' else ['trained','zero'],'local_gate':.005,'active_floor':1e-6,'new_free_generation_requests':0,'observer_control':'exact same full prior arm output hashes, otherwise diagnostic only'}
 write(O/'plan.json',plan)
 result={'status':'PARTIAL_TRAINED_BRIDGE','plan_sha256':sha(O/'plan.json'),'arms':{},'technical_qualification':'HOLD_UNCHANGED','new_free_generation_requests':0}
 def save():write(O/'result.json',result)
 for a in plan['arms']:
  e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE='loop' if k=='l01' else 'off',MT_R32_FFN_LOOP_MODE='off',MT_R38_ENGRAM_MODE='on' if k=='n02' else 'off',LD_LIBRARY_PATH=str(lib.parent)+':'+str(B)+':'+str(C/'lib'))
  for key in ('GGML_CUDA_DISABLE_FUSION','GGML_CUDA_CUBLAS_COMPUTE_TYPE','MT_R38_LOOP_SIDECAR','MT_R38_ENGRAM_ASSETS'):e.pop(key,None)
  if k=='n02':
   assets=trained if a=='trained' else prior/(a+'-assets')
   if a!='trained':
    for n,h in p0['derived_control_assets'][a].items():pin(assets/n,h)
   e['MT_R38_ENGRAM_ASSETS']=str(assets);e['MT_R38_BRIDGE_GATHER']=str(O/(a+'-gather.f32'))
  else:
   w=trained/'loop.f32' if a=='trained' else prior/'zero.f32'
   if a=='zero':pin(w,p0['derived_control_assets']['zero.f32'])
   e['MT_R38_LOOP_SIDECAR']=str(w)
  log=O/(a+'.log');peak=0;start=time.monotonic()
  with log.open('x') as f:
   proc=subprocess.Popen([str(exe),str(model),str(panel/'inputs.txt'),str(O/a),str(lib),'1' if a=='trained' else '0'],env=e,stdout=f,stderr=subprocess.STDOUT)
   try:
    while proc.poll() is None:
     if time.monotonic()-start>360:raise RuntimeError('arm watchdog')
     q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
     if q.returncode==0:peak=max(peak,int(q.stdout.strip().splitlines()[0]))
     time.sleep(.5)
   finally:
    if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
  got={f.name:sha(f) for f in (O/a).glob('*.f32')};ref=r0['arms'][a]['logit_hashes']
  traces={f.name:sha(f) for f in (O/a/'bridge').glob('*.f32')}
  result['arms'][a]={'exit':proc.returncode,'observer_exact':got==ref,'output_count':len(got),'different_outputs':sorted(n for n in set(got)|set(ref) if got.get(n)!=ref.get(n)),'trace_hashes':traces,'peak_sampled_mib':peak,'log_sha256':sha(log)}
  if k=='n02' and (O/(a+'-gather.f32')).exists():result['arms'][a]['gather_sha256']=sha(O/(a+'-gather.f32'))
  save()
  print('ARM',k,a,proc.returncode,got==ref,len(traces),flush=True)
  if proc.returncode!=0:return
 result['status']='ACTUAL_BRIDGE_OBSERVATIONS_CAPTURED';result['observer_parity_all']=all(v['observer_exact'] for v in result['arms'].values());result['wall_seconds']=round(time.monotonic()-t,3);save()
if __name__=='__main__':run(P.Path(sys.argv[1]),P.Path(sys.argv[2]),sys.argv[3])
