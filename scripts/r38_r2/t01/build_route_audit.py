"""Reuse the exact CUDA build recipe/object files, replacing ONE host source and object.
Run only under admitted V100 CPU lease; original tree/build untouched."""
import hashlib,json,os,pathlib as P,shlex,subprocess,sys,time
from prepare_route_audit import change
from prepare_dispatch_observer import PIN
R=P.Path.home()/'.cache/mt-pruning'; B=R/'r28-flex/build'; C=R/'r20-r1/conda'
S=R/'r28-flex/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu'
LIB=B/'bin/libggml-cuda.so.1.1.0'; LIBPIN='a6f737ab6b63d7bb608ddc38517b72fc480801f7fedecbe4d607c78f656e956e'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def replace_one(a,x,y):
 assert a.count(x)==1,(x,a.count(x));return [y if t==x else t for t in a]
def run(out):
 assert not out.exists();out.mkdir(mode=0o700)
 assert sha(S)==PIN and sha(LIB)==LIBPIN
 src=out/'ggml-cuda.cu';src.write_bytes(change(S.read_bytes()))
 cc=[r for r in json.loads((B/'compile_commands.json').read_text()) if r['file']==str(S)]
 assert len(cc)==1 and cc[0]['directory']==str(B)
 cc=cc[0]; obj=P.Path(cc['output']); rel=str(obj.relative_to(B)); assert obj.is_file()
 cmd=shlex.split(cc['command']); assert cmd[0]==str(C/'bin/nvcc')
 new_obj=out/'ggml-cuda.cu.o'
 compile_args=replace_one(replace_one(cmd,str(S),str(src)),rel,str(new_obj))
 # quote includes must still resolve relative to exact original source directory
 compile_args[1:1]=['-I'+str(S.parent)]
 ninja=subprocess.check_output([str(C/'bin/ninja'),'-t','commands','bin/libggml-cuda.so.1.1.0'],cwd=B,text=True).splitlines()
 raw=[l for l in ninja if ' -o bin/libggml-cuda.so.1.1.0 ' in l];assert len(raw)==1
 link=shlex.split(raw[0]);assert link[:2]==[':','&&'] and link[-2:]==['&&',':']
 link=link[2:-2];assert link[0]==str(C/'bin/x86_64-conda-linux-gnu-gcc') and '&&' not in link
 old_dep='-Wl,--dependency-file=ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/link.d'
 target=out/'libggml-cuda.so.1.1.0'
 link_args=replace_one(replace_one(replace_one(link,'bin/libggml-cuda.so.1.1.0',str(target)),rel,str(new_obj)),old_dep,'-Wl,--dependency-file='+str(out/'link.d'))
 objs=[B/t for t in link if t.endswith('.o')]
 assert obj in objs and len(objs)>20 and all(p.is_file() for p in objs)
 before={str(p.relative_to(B)):sha(p) for p in objs}
 plan={'source_sha256':PIN,'observer_source_sha256':sha(src),'baseline_cuda_sha256':LIBPIN,'compile_recipe_sha256':hashlib.sha256(cc['command'].encode()).hexdigest(),'link_recipe_sha256':hashlib.sha256(raw[0].encode()).hexdigest(),'compile_args':compile_args,'link_args':link_args,'object_hashes':before,'source_dir':str(S.parent),'build_dir':str(B),'no_model_calls':True}
 (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 for name,args in [('compile',compile_args),('link',link_args)]:
  with (out/(name+'.log')).open('x') as f:
   p=subprocess.run(args,cwd=B,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=600)
  if p.returncode:raise RuntimeError(name+' failed rc='+str(p.returncode))
 for name in ('libggml-cuda.so','libggml-cuda.so.1'):(out/name).symlink_to(target.name)
 assert sha(S)==PIN and sha(LIB)==LIBPIN and all(sha(B/p)==h for p,h in before.items())
 r={'status':'ACTUAL_ISOLATED_BUILD_NOT_MODEL_PROOF','plan_sha256':sha(out/'plan.json'),'observer_library_sha256':sha(target),'new_object_sha256':sha(new_obj),'original_objects_unchanged':len(before),'original_source_and_lib_unchanged':True,'logs':{n:sha(out/(n+'.log')) for n in ('compile','link')}}
 (out/'result.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
if __name__=='__main__':run(P.Path(sys.argv[1]).resolve())
