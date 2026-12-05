// R32 minimal native fixed-prefix probe. Reuses the historical read-only observer.
// Diagnostic only: shared partial offload, no sampling, no model mutation.
#include "observer-evidence-v3.hpp"
#include "llama.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
namespace fs=std::filesystem;
void need(bool x,const std::string &msg){if(!x)throw std::runtime_error(msg);}
struct Capture {
 Observer reader;
 std::map<std::string,std::vector<float>> last;
 int nt=0,width=0;
 std::string error;
 static int expected(const std::string &n,int width){
   for(auto tag:{"ffn_norm","l_out","ffn_moe_out"})if(n.rfind(std::string(tag)+"-",0)==0)return 2048;
   for(auto tag:{"ffn_moe_logits","ffn_moe_probs","ffn_moe_probs_biased"})if(n.rfind(std::string(tag)+"-",0)==0)return width;
   for(auto tag:{"ffn_moe_topk","ffn_moe_weights_scaled"})if(n.rfind(std::string(tag)+"-",0)==0)return 8;
   return 0;
 }
 static bool cb(ggml_tensor *t,bool ask,void *opaque) noexcept {
   auto &s=*static_cast<Capture*>(opaque);
   try{
     std::string n=t->name;
     auto dash=n.rfind('-');
     int w=expected(n,s.width);
     if(!w||dash==std::string::npos||n.substr(dash+1).empty()||n.substr(dash+1).find_first_not_of("0123456789")!=std::string::npos)return !ask;
     if(ask)return true;
     need(!s.last.count(n),"duplicate "+n);
     need(s.last.size()<400,"tensor cap");
     auto c=s.reader.read(t);
     need(c.values.size()==size_t(w)*s.nt,"shape "+n);
     if(n.rfind("ffn_moe_weights_scaled-",0)==0)need(c.shape==std::vector<int64_t>{1,8,s.nt,1},"weights shape "+n);
     else need(c.shape==std::vector<int64_t>{w,s.nt,1,1},"shape "+n);
     if(n.rfind("ffn_moe_topk-",0)==0)need(c.type==GGML_TYPE_I32,"ID dtype");
     std::vector<float> a;for(auto i=c.values.end()-w;i!=c.values.end();++i){need(std::isfinite(*i),"nonfinite "+n);a.push_back(float(*i));}
     s.last.emplace(n,std::move(a));return true;
   }catch(std::exception const&e){s.error=e.what();return false;}catch(...){s.error="callback error";return false;}
 }
 void validate(){
   need(error.empty(),error);
   need(last.size()==2+47*8,"trace inventory "+std::to_string(last.size()));
   for(int l=0;l<48;++l){
     auto suffix="-"+std::to_string(l);
     for(auto tag:{"ffn_norm","l_out"})need(last.count(tag+suffix),"missing "+std::string(tag)+suffix);
     if(!l)continue;
     for(auto tag:{"ffn_moe_logits","ffn_moe_probs","ffn_moe_probs_biased","ffn_moe_topk","ffn_moe_weights_scaled","ffn_moe_out"})need(last.count(tag+suffix),"missing "+std::string(tag)+suffix);
     std::set<int> ids;double sum=0;
     auto &v=last.at("ffn_moe_topk"+suffix);auto &w=last.at("ffn_moe_weights_scaled"+suffix);
     for(int i=0;i<8;++i){need(v[i]>=0&&v[i]<width&&int(v[i])==v[i]&&ids.insert(int(v[i])).second,"route ID");need(w[i]>=0,"weight");sum+=w[i];}
     need(std::abs(sum-2.826)<1e-4,"route weight norm");
   }
 }
};
template<class T>void wr(std::ofstream &o,T x){o.write(reinterpret_cast<const char*>(&x),sizeof(x));}
void run(llama_model *m,const std::vector<llama_token> &ids,int prompt,int width,bool on,const fs::path &path){
  Capture cap;cap.width=width;
  auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=32;cp.n_ubatch=32;cp.n_threads=8;cp.n_threads_batch=8;cp.n_seq_max=1;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.offload_kqv=true;cp.op_offload=true;cp.moe_cache_size=0;
  if(on){cp.cb_eval=Capture::cb;cp.cb_eval_user_data=&cap;}
  std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(m,cp),llama_free);need(bool(ctx),"context");
  int nv=llama_vocab_n_tokens(llama_model_get_vocab(m));need(nv==120832,"vocab");
  need(!fs::exists(path),"fresh output");std::ofstream o(path,std::ios::binary);need(bool(o),"output");
  wr(o,uint32_t(0x52333231));wr(o,int32_t(nv));wr(o,int32_t(prompt));wr(o,int32_t(ids.size()));wr(o,int32_t(width));wr(o,int32_t(on));
  int pos=0,steps=0;
  while(pos<int(ids.size())){
    int count=pos<prompt?std::min(32,prompt-pos):1;cap.nt=count;cap.last.clear();cap.error.clear();
    auto b=llama_batch_init(count,0,1);b.n_tokens=count;
    for(int i=0;i<count;++i){b.token[i]=ids[pos+i];b.pos[i]=pos+i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=1;}
    int rc=llama_decode(ctx.get(),b);llama_batch_free(b);
    need(rc==0&&cap.error.empty(),"decode "+cap.error);
    need(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==pos+count-1,"KV position");
    if(on)cap.validate();
    const float *v=llama_get_logits_ith(ctx.get(),count-1);need(v,"logits");for(int i=0;i<nv;++i)need(std::isfinite(v[i]),"nonfinite logits");
    wr(o,int32_t(pos));wr(o,int32_t(count));wr(o,int32_t(cap.last.size()));o.write(reinterpret_cast<const char*>(v),nv*sizeof(float));
    for(auto &[n,a]:cap.last){wr(o,uint32_t(n.size()));o.write(n.data(),n.size());wr(o,uint32_t(a.size()));o.write(reinterpret_cast<const char*>(a.data()),a.size()*sizeof(float));}
    o.flush();need(bool(o),"write");pos+=count;++steps;
    std::cout<<"STEP "<<path.filename().string()<<" "<<steps<<" POS "<<pos<<" TENSORS "<<cap.last.size()<<std::endl;
  }
  wr(o,int32_t(-1));o.flush();need(bool(o),"end");std::cout<<"COMPLETE "<<path.filename().string()<<" "<<steps<<std::endl;
}
int main(int argc,char**argv){
 try{
  need(argc==6,"usage: capture-wave model width input output-dir mode(off/on/both)");
  std::string mode=argv[5];need(mode=="off"||mode=="on"||mode=="both","mode");
  int width=std::stoi(argv[2]);need(width==64||width==128,"width");std::ifstream in(argv[3]);int n;need(bool(in>>n)&&n>=1&&n<=64,"sample count");
  std::vector<std::pair<int,std::vector<llama_token>>> inputs;
  for(int s=0;s<n;++s){int p,k;need(bool(in>>p>>k)&&p>0&&p<=512&&k>=1&&p+k<=512,"input length");std::vector<llama_token> ids(p+k);for(auto&t:ids)need(bool(in>>t)&&t>=0&&t<120832,"token");inputs.emplace_back(p,std::move(ids));}
  std::string extra;need(!(in>>extra),"extra input");need(fs::create_directory(argv[4]),"fresh output dir");
  ggml_backend_load_all();llama_backend_init();
  auto mp=llama_model_default_params();mp.n_gpu_layers=24;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.check_tensors=false;mp.load_mtp=false;
  std::unique_ptr<llama_model,decltype(&llama_model_free)> m(llama_model_load_from_file(argv[1],mp),llama_model_free);
  need(bool(m)&&llama_model_n_layer(m.get())==48&&llama_model_n_embd(m.get())==2048,"model profile");
  for(int i=0;i<n;++i)for(int on=0;on<2;++on)if(mode=="both"||(mode=="on")==bool(on))run(m.get(),inputs[i].second,inputs[i].first,width,on,fs::path(argv[4])/(std::to_string(i)+"-"+std::to_string(on)+".bin"));
  m.reset();llama_backend_free();return 0;
 }catch(std::exception const&e){std::cerr<<e.what()<<std::endl;return 1;}
}
