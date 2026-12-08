"""Add same-context, same-batch suffix intervention to the already compiled direct witness.
No extra model configuration, no additional context, no generation. Only direct repaired arms enable it."""
import hashlib,pathlib as P,sys,subprocess,os,json
PIN='16442e0e890dd50036a87a7c844c297565df5d67dc99250ec849dcf772cc4265'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def change(raw):
 assert hashlib.sha256(raw).hexdigest()==PIN
 s=raw.decode()
 a='  std::vector<llama_token> first;'
 s=s.replace(a,a+'\n  std::vector<std::vector<llama_token>> causal_rows;')
 a='   if(i==0)first=ids;'
 s=s.replace(a,a+'\n   causal_rows.push_back(ids);')
 a='  reset();ctx.reset();m.reset();llama_backend_free();'
 b=r'''  // Run after the original frozen schedules. No new output file or observer.
  if (std::getenv("R38_T01_CAUSAL_DIRECT")) {
   need(causal_rows.size()==4,"causal rows");
   for(int row=0;row<4;++row) {
    auto ids=causal_rows[row];need(ids.size()>=32,"causal 32");
    ids.resize(32);auto changed=ids;
    for(int j=16;j<32;++j) {
     changed[j]=causal_rows[(row+1)%4][j % causal_rows[(row+1)%4].size()];
     if(changed[j]==ids[j])changed[j]=(ids[j]+1)%nv;
    }
    auto sample=[&](const std::vector<llama_token>& seq) {
     reset();capture.clear();current_row=row;current_schedule="causal";
     decode(seq.data(),32);
     std::vector<float> prefix;
     for(int j=0;j<16;++j){auto p=llama_get_logits_ith(ctx.get(),j);need(p,"causal logits");for(int k=0;k<nv;++k)need(std::isfinite(p[k]),"causal finite");prefix.insert(prefix.end(),p,p+nv);}
     return prefix;
    };
    auto a=sample(ids);auto b=sample(changed);auto c=sample(ids);
    need(a==b&&a==c,"causal prefix or sequence reset mismatch");
    std::cout<<"R38_CAUSAL_PASS "<<row<<" 16 32"<<std::endl;
   }
  }
  reset();ctx.reset();m.reset();llama_backend_free();'''
 assert s.count(a)==1
 return s.replace(a,b).encode()
def build(S,O):
 assert not O.exists();O.mkdir(mode=0o700)
 old=S/'build-v1';p=old/'direct.cpp';q=O/'direct.cpp';q.write_bytes(change(p.read_bytes()))
 plan=json.loads((old/'result.json').read_text())['witnesses']['direct'];assert sha(old/'direct')==plan['executable_sha256']
 cmd=[str(q) if x==str(p) else str(O/'direct') if x==str(old/'direct') else x for x in plan['command']]
 assert str(q) in cmd and str(O/'direct') in cmd
 C=P.Path.home()/'.cache/mt-pruning/r20-r1/conda'
 with (O/'compile.log').open('x') as f:subprocess.run(cmd,env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ['PATH'],LD_LIBRARY_PATH=str(C/'lib')),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=90)
 (O/'result.json').write_text(json.dumps({'status':'ACTUAL_CAUSAL_WITNESS_COMPILED_NOT_RUN','source_sha256':sha(q),'executable_sha256':sha(O/'direct'),'command':cmd,'compile_log_sha256':sha(O/'compile.log'),'model_configs':0},indent=2)+'\n')
if __name__=='__main__':build(P.Path(sys.argv[1]),P.Path(sys.argv[2]))
