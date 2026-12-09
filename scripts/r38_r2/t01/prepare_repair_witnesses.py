"""Compile-only preparation: preserve prior schedules and add loaded library identity checks."""
import pathlib as P,hashlib,json,sys,subprocess,os
R=P.Path.home()/'.cache/mt-pruning';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def change(raw):
 s=raw.decode()
 a='  need(argc==7,"model inputs output-dir expected-library full-context flag expected-cuda-library");'
 b='  need(argc==6,"model inputs output-dir expected-library full-context flag");'
 assert (s.count(a),s.count(b)) in ((1,0),(0,1))
 s=s.replace(a,'  need(argc==8,"model inputs output expected-llama context expected-cuda expected-base");').replace(b,'  need(argc==8,"model inputs output expected-llama context expected-cuda expected-base");')
 x='  ggml_backend_load_all();llama_backend_init();'
 assert s.count(x)==1
 s=s.replace(x,x+'''
  Dl_info base_di{};
  void * base_fn=dlsym(RTLD_DEFAULT,"ggml_gallocr_reserve");
  need(base_fn&&dladdr(base_fn,&base_di)!=0,"base dladdr");
  need(fs::canonical(base_di.dli_fname)==fs::canonical(argv[7]),"wrong base library");
  std::cout<<"R38_LIBRARY_BASE "<<fs::canonical(base_di.dli_fname)<<std::endl;
''')
 if b in raw.decode():
  s=s.replace(x,x+'''
  Dl_info cuda_di{};
  void * cuda_fn=dlsym(RTLD_DEFAULT,"ggml_backend_cuda_init");
  need(cuda_fn&&dladdr(cuda_fn,&cuda_di)!=0,"cuda dladdr");
  need(fs::canonical(cuda_di.dli_fname)==fs::canonical(argv[6]),"wrong CUDA library");
''')
 return s.encode()
def build(srcdir,out):
 assert not out.exists();out.mkdir(mode=0o700)
 env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
 results={}
 for name in ('direct','loop_bridge','engram_bridge'):
  src=srcdir/(name+'.cpp');gen=out/(name+'.cpp');gen.write_bytes(change(src.read_bytes()))
  exe=out/name
  cmd=[str(C/'bin/x86_64-conda-linux-gnu-g++'),'-std=c++17','-O2','-I'+str(R/'r28-flex/llama.cpp/include'),'-I'+str(R/'r28-flex/llama.cpp/ggml/include'),str(gen),'-L'+str(B),'-lllama','-lggml','-lggml-cpu','-lggml-cuda','-lggml-base','-Wl,-rpath-link,'+str(B),str(C/'targets/x86_64-linux/lib/stubs/libcuda.so'),'-ldl','-o',str(exe)]
  log=out/(name+'.compile.log')
  with log.open('x') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=90)
  results[name]={'source_sha256':sha(src),'generated_sha256':sha(gen),'executable_sha256':sha(exe),'compile_log_sha256':sha(log),'command':cmd}
 (out/'result.json').write_text(json.dumps({'status':'ACTUAL_WITNESSES_COMPILED_NO_MODEL_LAUNCH','witnesses':results,'model_configs':0},indent=2)+'\n')
if __name__=='__main__':build(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
