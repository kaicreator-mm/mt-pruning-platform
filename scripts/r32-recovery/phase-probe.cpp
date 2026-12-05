// R32 minimal phase-gated native adapter intervention.
// Fresh context per arm. Identical split prefill, fixed-prefix distribution probe.
// No callback, no permanent model edits. Research only.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
void need(bool x,const char *m){if(!x)throw std::runtime_error(m);}
template<class T> void wr(std::ofstream &o,T x){o.write(reinterpret_cast<const char*>(&x),sizeof(x));}
struct Row {std::vector<llama_token> prompt,prefix;};
void decode(llama_context *c,const std::vector<llama_token>& t,int start,int count,int pos){
  auto b=llama_batch_init(count,0,1);b.n_tokens=count;
  for(int i=0;i<count;++i){b.token[i]=t[start+i];b.pos[i]=pos+i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=i==count-1;}
  int rc=llama_decode(c,b);llama_batch_free(b);need(rc==0,"decode");
  need(llama_memory_seq_pos_max(llama_get_memory(c),0)==pos+count-1,"KV position");
}
void toggle(llama_context *c,llama_adapter_lora *a,int mode){
  if(mode<0)need(llama_set_adapters_lora(c,nullptr,0,nullptr)==0,"clear adapter");
  else{float scale=mode==0?0.f:1.f;need(llama_set_adapters_lora(c,&a,1,&scale)==0,"set adapter");}
}
llama_token capture(llama_context *c,int nv,int pos,std::ofstream &o){
  auto v=llama_get_logits_ith(c,-1);need(v,"logits");
  for(int i=0;i<nv;++i)need(std::isfinite(v[i]),"nonfinite");
  wr(o,int32_t(pos));o.write(reinterpret_cast<const char*>(v),nv*sizeof(float));
  return llama_token(std::max_element(v,v+nv)-v);
}
void run(llama_model*m,llama_adapter_lora*a,const Row&r,int arm,const fs::path&path){
  auto cp=llama_context_default_params();cp.n_ctx=1024;cp.n_batch=32;cp.n_ubatch=32;
  cp.n_threads=8;cp.n_threads_batch=8;cp.n_seq_max=1;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;
  cp.offload_kqv=true;cp.op_offload=true;cp.moe_cache_size=0;
  std::unique_ptr<llama_context,decltype(&llama_free)> c(llama_init_from_model(m,cp),llama_free);need(bool(c),"ctx");
  int p=int(r.prompt.size()),nv=llama_vocab_n_tokens(llama_model_get_vocab(m));need(nv==120832,"vocab");
  need(!fs::exists(path),"fresh output");std::ofstream o(path,std::ios::binary);need(bool(o),"output");
  wr(o,uint32_t(0x52333241));wr(o,int32_t(arm));wr(o,int32_t(p));wr(o,int32_t(nv));
  for(int pos=0;pos<p-1;){int n=std::min(32,p-1-pos);decode(c.get(),r.prompt,pos,n,pos);pos+=n;}
  if(arm!=0)toggle(c.get(),a,arm==1?0:1);
  decode(c.get(),r.prompt,p-1,1,p-1);
  auto first=capture(c.get(),nv,p-1,o);
  if(arm!=0){llama_synchronize(c.get());toggle(c.get(),a,-1);}
  need(llama_memory_seq_pos_max(llama_get_memory(c.get()),0)==p-1,"KV lost after toggle");
  // Fixed-prefix response positions for direct distribution comparison.
  for(int i=0;i<8;++i){decode(c.get(),r.prefix,i,1,p+i);capture(c.get(),nv,p+i,o);}
  wr(o,int32_t(-1));o.flush();need(bool(o),"write");
  std::cout<<"DONE "<<path.filename().string()<<" FIRST "<<first<<std::endl;
}
int main(int argc,char**argv){
 try{
  need(argc==5,"usage: phase-probe model adapter inputs output-dir");std::ifstream in(argv[3]);int n;need(bool(in>>n)&&n==4,"samples");
  std::vector<Row> rr;
  for(int j=0;j<n;++j){int p,k;need(bool(in>>p>>k)&&p>1&&p<=504&&k==8,"length");Row r;r.prompt.resize(p);r.prefix.resize(k);
    for(auto *v:{&r.prompt,&r.prefix})for(auto&t:*v)need(bool(in>>t)&&t>=0&&t<120832,"token");rr.push_back(std::move(r));}
  std::string extra;need(!(in>>extra),"trailing input");need(fs::create_directory(argv[4]),"fresh output dir");
  ggml_backend_load_all();llama_backend_init();
  auto mp=llama_model_default_params();mp.n_gpu_layers=24;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.check_tensors=false;mp.load_mtp=false;
  std::unique_ptr<llama_model,decltype(&llama_model_free)> m(llama_model_load_from_file(argv[1],mp),llama_model_free);
  need(bool(m)&&llama_model_n_layer(m.get())==48&&llama_model_n_embd(m.get())==2048,"model");
  std::unique_ptr<llama_adapter_lora,decltype(&llama_adapter_lora_free)> a(llama_adapter_lora_init(m.get(),argv[2]),llama_adapter_lora_free);need(bool(a),"adapter");
  for(int j=0;j<n;++j)for(int arm=0;arm<3;++arm)run(m.get(),a.get(),rr[j],arm,fs::path(argv[4])/(std::to_string(j)+"-"+std::to_string(arm)+".bin"));
  a.reset();m.reset();llama_backend_free();return 0;
 }catch(std::exception const&e){std::cerr<<e.what()<<std::endl;return 1;}
}
