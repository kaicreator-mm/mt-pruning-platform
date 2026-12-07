// R33 full block loop exact library witness. Full GPU or CPU, no partial split.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
int main(int argc,char**argv){
 try{
  need(argc==6,"model inputs output-dir expected-library gpu-layers");
  Dl_info info{};need(dladdr(reinterpret_cast<void*>(&llama_decode),&info)!=0,"dladdr");
  need(fs::canonical(info.dli_fname)==fs::canonical(argv[4]),"wrong library");
  const char* raw=std::getenv("MT_R33_BLOCK_LOOP_MODE");need(raw,"explicit mode");
  std::string mode(raw);need(mode=="off"||mode=="identity"||mode=="loop","mode");
  int gpu=std::stoi(argv[5]);need(gpu==0||gpu==999,"all GPU or CPU only");
  std::ifstream in(argv[2]);int count;need(bool(in>>count)&&count>0&&count<=32,"count");
  need(fs::create_directory(argv[3]),"fresh output");
  ggml_backend_load_all();llama_backend_init();
  auto mp=llama_model_default_params();mp.n_gpu_layers=gpu;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.load_mtp=false;
  std::unique_ptr<llama_model,decltype(&llama_model_free)>m(llama_model_load_from_file(argv[1],mp),llama_model_free);
  need(bool(m)&&llama_model_n_layer(m.get())==(mode=="off"?48:52)&&llama_model_n_embd(m.get())==2048,"model shape");
  auto vocab=llama_model_get_vocab(m.get());int nv=llama_vocab_n_tokens(vocab);need(nv==120832,"vocab");
  for(int i=0;i<count;++i){
   int dir,p;need(bool(in>>dir>>p)&&dir>=0&&dir<=1&&p>0&&p+640<=2048,"input");
   std::vector<llama_token>prompt(p);for(auto&t:prompt)need(bool(in>>t)&&t>=0&&t<nv,"prompt token");
   auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=32;cp.n_ubatch=32;cp.n_threads=8;cp.n_threads_batch=8;cp.n_seq_max=1;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.offload_kqv=gpu!=0;cp.op_offload=gpu!=0;cp.moe_cache_size=0;
   std::unique_ptr<llama_context,decltype(&llama_free)>ctx(llama_init_from_model(m.get(),cp),llama_free);need(bool(ctx),"context");
   int pos=0;const float*v=nullptr;
   auto decode=[&](const llama_token*ids,int n){
    auto b=llama_batch_init(n,0,1);b.n_tokens=n;
    for(int j=0;j<n;++j){b.token[j]=ids[j];b.pos[j]=pos+j;b.n_seq_id[j]=1;b.seq_id[j][0]=0;b.logits[j]=1;}
    int rc=llama_decode(ctx.get(),b);llama_batch_free(b);need(rc==0,"decode");pos+=n;
    need(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==pos-1,"KV position");
    v=llama_get_logits_ith(ctx.get(),n-1);need(v,"logits");
    for(int j=0;j<nv;++j)need(std::isfinite(v[j]),"nonfinite logits");
   };
   auto start=std::chrono::steady_clock::now();
   for(int j=0;j<p;){int n=std::min(32,p-j);decode(prompt.data()+j,n);j+=n;}
   auto prefill=std::chrono::steady_clock::now();
   {std::ofstream f(fs::path(argv[3])/(std::to_string(i)+".logits.f32"),std::ios::binary);f.write(reinterpret_cast<const char*>(v),nv*sizeof(float));need(bool(f),"first logits");}
   std::vector<llama_token>tokens;bool eos=false;
   for(int j=0;j<640;++j){llama_token t=std::max_element(v,v+nv)-v;tokens.push_back(t);if(llama_vocab_is_eog(vocab,t)){eos=true;break;}if(j+1<640)decode(&t,1);}
   auto end=std::chrono::steady_clock::now();
   std::ofstream out(fs::path(argv[3])/(std::to_string(i)+".json"));need(bool(out),"output");
   out<<"{\"mode\":\""<<mode<<"\",\"direction\":"<<dir<<",\"finish\":\""<<(eos?"stop":"length")<<"\",\"prefill_ms\":"<<std::chrono::duration<double,std::milli>(prefill-start).count()<<",\"decode_ms\":"<<std::chrono::duration<double,std::milli>(end-prefill).count()<<",\"kv_final\":"<<pos-1<<",\"raw_tokens\":[";
   for(size_t j=0;j<tokens.size();++j){if(j)out<<",";out<<tokens[j];}out<<"]}\n";out.flush();need(bool(out),"terminal");
   std::cout<<"COMPLETE "<<i<<" "<<mode<<" "<<tokens.size()<<std::endl;
  }
  std::string extra;need(!(in>>extra),"trailing input");m.reset();llama_backend_free();return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
