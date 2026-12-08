// Original backend L0 attention subpath observer.
// Callback may change CUDA fusion/scheduling; compare against exact prior
// callback-free outputs before making any claim about causal origin.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <regex>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
struct observer {
 bool active=false;
 std::map<std::string,std::vector<float>> captured;
 static bool call(ggml_tensor*t,bool ask,void*ptr){
  auto&o=*static_cast<observer*>(ptr);
  if(!o.active)return false;
  static const std::regex wanted("^(attn_norm|Qcur|Kcur|Vcur|kqv_out|attn_out)-0$");
  std::string name=t->name;
  if(!std::regex_match(name,wanted))return false;
  // Restrict raw Q/K/V to their actual projection ops. Reshapes may
  // reuse the same callback names but are not separate projections.
  bool raw=name=="Qcur-0"||name=="Kcur-0"||name=="Vcur-0";
  if(raw && t->op!=GGML_OP_MUL_MAT)return false;
  if(ask)return true;
  int width=(name=="Qcur-0"||name=="kqv_out-0")?4096:
      (name=="Kcur-0"||name=="Vcur-0")?512:2048;
  need(t->type==GGML_TYPE_F32&&t->ne[0]==width&&t->nb[0]==4&&t->ne[1]>0&&t->ne[2]==1&&t->ne[3]==1,"attention trace tensor shape");
  std::vector<float> v(width);
  ggml_backend_tensor_get(t,v.data(),(t->ne[1]-1)*t->nb[1],v.size()*4);
  need(std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);}),"trace finite");
  need(o.captured.emplace(name,std::move(v)).second,"duplicate trace");
  std::cout<<"TENSOR "<<name<<" "<<t->ne[0]<<" "<<t->ne[1]<<" "<<ggml_op_name(t->op)<<std::endl;
  return true;
 }
};
int main(int argc,char **argv){
 try{
  need(argc==5,"model inputs outdir library");
  Dl_info di{};need(dladdr(reinterpret_cast<void*>(&llama_decode),&di)!=0,"dladdr");need(fs::canonical(di.dli_fname)==fs::canonical(argv[4]),"library");
  std::ifstream in(argv[2]);int nr;need(bool(in>>nr)&&nr==2,"inputs");need(fs::create_directory(argv[3]),"fresh outdir");
  ggml_backend_load_all();llama_backend_init();
  auto mp=llama_model_default_params();mp.n_gpu_layers=999;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.load_mtp=false;
  std::unique_ptr<llama_model,decltype(&llama_model_free)> m(llama_model_load_from_file(argv[1],mp),llama_model_free);
  need(bool(m)&&llama_model_n_layer(m.get())==48,"original48");
  int nv=llama_vocab_n_tokens(llama_model_get_vocab(m.get()));need(nv==120832,"vocab");
  observer obs;
  auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=32;cp.n_ubatch=32;cp.n_threads=8;cp.n_threads_batch=8;cp.n_seq_max=1;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.offload_kqv=true;cp.op_offload=true;cp.moe_cache_size=0;cp.cb_eval=observer::call;cp.cb_eval_user_data=&obs;
  std::unique_ptr<llama_context,decltype(&llama_free)>ctx(llama_init_from_model(m.get(),cp),llama_free);need(bool(ctx),"ctx");
  auto mem=llama_get_memory(ctx.get());
  for(int row=0;row<nr;++row){
   int d,n;need(bool(in>>d>>n)&&n>=8&&n<2048,"len");std::vector<llama_token> ids(n);for(auto&t:ids)need(bool(in>>t)&&t>=0&&t<nv,"token");
   for(int chunk:{32,1}){
    llama_memory_clear(mem,true);need(llama_memory_seq_pos_max(mem,0)==-1,"clear");obs.captured.clear();obs.active=false;
    std::string mode=chunk==32?"chunk":"token";auto p=fs::path(argv[3])/(std::to_string(row)+"-"+mode);need(fs::create_directory(p),"trace dir");
    for(int pos=0;pos<n;){
     int count=std::min(chunk,n-pos);obs.active=pos+count==n;
     auto b=llama_batch_init(count,0,1);b.n_tokens=count;
     for(int j=0;j<count;++j){b.token[j]=ids[pos+j];b.pos[j]=pos+j;b.n_seq_id[j]=1;b.seq_id[j][0]=0;b.logits[j]=1;}
     int rc=llama_decode(ctx.get(),b);llama_batch_free(b);need(rc==0,"decode");pos+=count;need(llama_memory_seq_pos_max(mem,0)==pos-1,"position");
     if(pos==n){auto*v=llama_get_logits_ith(ctx.get(),count-1);need(v!=nullptr,"logits");std::ofstream f(p/"logits.f32",std::ios::binary);f.write((const char*)v,nv*4);need(bool(f),"save logits");}
    }
    obs.active=false;
    for(auto&[name,v]:obs.captured){std::ofstream f(p/(name+".f32"),std::ios::binary);f.write((const char*)v.data(),v.size()*4);need(bool(f),"save trace");}
    std::cout<<"TRACE "<<row<<" "<<mode<<" "<<obs.captured.size()<<std::endl;
   }
  }
  ctx.reset();m.reset();llama_backend_free();std::cout<<"PASS"<<std::endl;return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
