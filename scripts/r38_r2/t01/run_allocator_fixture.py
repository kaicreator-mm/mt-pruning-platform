"""Actual synthetic CUDA and CPU allocation fixtures, no model configurations."""
import json,pathlib as P,os,subprocess,hashlib,sys
R=P.Path.home()/'.cache/mt-pruning';S=R/'r38-r2-t01-allocator-repair-v1';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(O):
 assert not O.exists();O.mkdir(mode=0o700)
 src=S/'allocator_fixture.cpp';exe=O/'fixture'
 old=B/'libggml-base.so.1.1.0';new=S/'build-v1/libggml-base.so.1.1.0'
 assert sha(old)=='f5f23cb9ffd543a2b2571c6a038bf9d279f0a2eb8d0b0008d2e210406dad87bd'
 build=json.loads((S/'build-v1/result.json').read_text());assert sha(new)==build['observer_library_sha256']
 assert build['original_objects_unchanged']==9 and build['original_source_and_lib_unchanged']
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 cmd=[str(C/'bin/x86_64-conda-linux-gnu-g++'),'-std=c++17','-O2','-I'+str(R/'r28-flex/llama.cpp/ggml/include'),str(src),'-L'+str(B),'-lggml','-lggml-base','-lggml-cpu','-lggml-cuda','-Wl,-rpath-link,'+str(B),str(C/'targets/x86_64-linux/lib/stubs/libcuda.so'),'-ldl','-o',str(exe)]
 subprocess.run(cmd,env=env,check=True,timeout=60)
 plan={'source_sha256':sha(src),'exe_sha256':sha(exe),'old_base':sha(old),'new_base':sha(new),'cuda_unchanged':sha(B/'libggml-cuda.so.1.1.0'),'compile':cmd,'build_result_sha256':sha(S/'build-v1/result.json'),'model_configurations':0}
 (O/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 out={};errors=[]
 for name,p in [('original',old),('candidate',new)]:
  e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LD_LIBRARY_PATH=':'.join(map(str,[p.parent,B,C/'lib'])))
  r=subprocess.run([str(exe),str(p)],env=e,capture_output=True,text=True,timeout=90)
  (O/(name+'.log')).write_text(r.stdout+r.stderr)
  rows={}
  for l in r.stdout.splitlines():
   a=l.split()
   if len(a)==4 and a[1] in ('reserve','reuse'):rows[' '.join(a[:2])]={'overlap':int(a[2]),'bytes':int(a[3])}
  out[name]={'exit':r.returncode,'rows':rows,'log_sha256':sha(O/(name+'.log'))}
  if r.returncode or len(rows)!=16:errors.append(name+' incomplete')
 if not errors:
  a,b=[out[k]['rows'] for k in ('original','candidate')]
  if set(a)!=set(b):errors.append('key mismatch')
  else:
   for k in a:
    if k.startswith(('target ','scheduler_target ')):
     if b[k]['overlap']!=0:errors.append(k+' candidate overlap')
    elif a[k]!=b[k]:errors.append(k+' non-target allocation changed')
   if not all(a[k]['overlap']==1 for k in ('target reserve','target reuse')):errors.append('fixture did not reproduce direct overlap')
 result={'status':'ACTUAL_FIXTURE_PASS_NOT_MODEL_QUALIFICATION' if not errors else 'HOLD_FIXTURE','plan_sha256':sha(O/'plan.json'),'results':out,'errors':errors,'model_configurations':0,'new_generation_requests':0,'new_updates':0}
 (O/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':run(P.Path(sys.argv[1]))
