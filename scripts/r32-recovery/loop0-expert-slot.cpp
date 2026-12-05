// Bounded first-nonfinite diagnostic for actual Loop0 graph. No quality claim.
// Hooks may alter scheduler splitting; retain prior no-hook failure separately.
#include "observer-evidence-v3.hpp"
#include "llama.h"
#include <algorithm>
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
struct Trace{
 Observer reader;int batch=0,seq=0;bool first=true;std::ofstream* out=nullptr;
 static bool select(const std::string&n){
  if(n.rfind("l_out-",0)==0||n.rfind("mt_r32_loop_",0)==0)return true;
  if(n.size()<3||n.substr(n.size()-3)!="-18")return false;
  for(auto t:{"ffn_inp-","ffn_norm-","ffn_moe_logits-","ffn_moe_probs-","ffn_moe_topk-","ffn_moe_weights_scaled-","ffn_moe_gate_up-","ffn_moe_gate-","ffn_moe_up-","ffn_moe_swiglu-","ffn_moe_silu-","ffn_moe_down-","ffn_moe_out-","ffn_shared_out-","ffn_out-"})if(n.rfind(t,0)==0)return true;
  return false;
 }
 static bool cb(ggml_tensor*t,bool ask,void*opaque)noexcept{
  auto&s=*static_cast<Trace*>(opaque);std::string n=t->name;
  if(!select(n))return !ask;if(ask)return true;
  try{
   auto v=s.reader.read(t);size_t nonfinite=0;double maxabs=0,sq=0;
   for(auto x:v.values){if(!std::isfinite(x))++nonfinite;else{maxabs=std::max(maxabs,std::abs(double(x)));sq+=double(x)*double(x);}}
   *s.out<<"{\"batch\":"<<s.batch<<",\"seq\":"<<s.seq++<<",\"name\":\""<<n<<"\",\"count\":"<<v.values.size()<<",\"nonfinite\":"<<nonfinite<<",\"maxabs\":"<<maxabs<<",\"rms\":"<<std::sqrt(sq/std::max<size_t>(1,v.values.size()-nonfinite))<<"}\n";
   if(n.size()>=3&&n.substr(n.size()-3)=="-18"&&n.rfind("ffn_moe_",0)==0){
    size_t width=size_t(v.shape[0]);
    *s.out<<"{\"detail\":\""<<n<<"\",\"seq\":"<<s.seq-1<<",\"shape\":["<<v.shape[0]<<","<<v.shape[1]<<","<<v.shape[2]<<","<<v.shape[3]<<"],\"bad_rows\":[";
    bool comma=false;for(size_t off=0;off<v.values.size();off+=width){size_t bad=0;for(size_t k=0;k<width;++k)bad+=!std::isfinite(v.values[off+k]);if(bad){if(comma)*s.out<<",";*s.out<<"["<<off/width<<","<<bad<<"]";comma=true;}}
    *s.out<<"]";
    if(n=="ffn_moe_topk-18"){*s.out<<",\"ids\":[";for(size_t j=0;j<v.values.size();++j){if(j)*s.out<<",";*s.out<<int(v.values[j]);}*s.out<<"]";}
    *s.out<<"}\n";
   }
   s.out->flush();return true;
  }catch(std::exception const&e){std::cerr<<"READ_FAIL "<<n<<" "<<e.what()<<std::endl;return false;}
 }
};
int main(int argc,char**argv){
 try{
  need(argc==6,"model witness-input trace-file library gpu-layers");
  Dl_info info{};need(dladdr(reinterpret_cast<void*>(&llama_decode),&info)!=0,"dladdr");need(fs::canonical(info.dli_fname)==fs::canonical(argv[4]),"loaded library");
  need(!fs::exists(argv[3]),"fresh trace");std::ofstream out(argv[3]);need(bool(out),"trace");
  const int gpu=std::stoi(argv[5]);need(gpu==0||gpu==24,"gpu");
  std::ifstream in(argv[2]);int n,d,p;need(bool(in>>n>>d>>p)&&n==2&&p>0&&p<512,"input");std::vector<llama_token>prompt(p);
  for(auto&t:prompt)need(bool(in>>t),"token");
  ggml_backend_load_all();llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=gpu;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.check_tensors=false;mp.load_mtp=false;
  std::unique_ptr<llama_model,decltype(&llama_model_free)>m(llama_model_load_from_file(argv[1],mp),llama_model_free);need(bool(m),"model");
  Trace trace;trace.out=&out;auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=32;cp.n_ubatch=32;cp.n_threads=8;cp.n_threads_batch=8;cp.n_seq_max=1;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.offload_kqv=true;cp.op_offload=true;cp.moe_cache_size=0;cp.cb_eval=Trace::cb;cp.cb_eval_user_data=&trace;
  std::unique_ptr<llama_context,decltype(&llama_free)>ctx(llama_init_from_model(m.get(),cp),llama_free);need(bool(ctx),"context");
  const float*v=nullptr;int pos=0;int nv=llama_vocab_n_tokens(llama_model_get_vocab(m.get()));
  auto decode=[&](const llama_token*ids,int n){
   auto b=llama_batch_init(n,0,1);b.n_tokens=n;
   for(int j=0;j<n;++j){b.token[j]=ids[j];b.pos[j]=pos+j;b.n_seq_id[j]=1;b.seq_id[j][0]=0;b.logits[j]=1;}
   int rc=llama_decode(ctx.get(),b);llama_batch_free(b);if(rc!=0){out<<"{\"terminal\":\"decode_error\",\"rc\":"<<rc<<"}\n";return false;}
   pos+=n;need(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==pos-1,"KV position");v=llama_get_logits_ith(ctx.get(),n-1);need(v,"logits");
   int bad=0;for(int j=0;j<nv;++j)if(!std::isfinite(v[j]))++bad;
   out<<"{\"batch\":"<<trace.batch++<<",\"logits_nonfinite\":"<<bad<<",\"pos\":"<<pos<<"}\n";out.flush();return bad==0;
  };
  bool finite=true;
  finite=decode(prompt.data(),std::min(32,p));
  // At most four generated tokens: isolate first prefill/decode failure, not quality.
  // Single actual first prefill batch only.
  out<<"{\"terminal\":\""<<(finite?"finite_prefix":"nonfinite_prefix")<<"\",\"pos\":"<<pos<<"}\n";out.flush();ctx.reset();m.reset();llama_backend_free();return 0;
 }catch(std::exception const&e){std::cerr<<e.what()<<std::endl;return 1;}
}
