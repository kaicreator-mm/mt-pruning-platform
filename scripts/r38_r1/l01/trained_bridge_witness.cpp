// Technical teacher-forced witness: never generate tokens or consume evaluation.
#include "llama.h"
#include "ggml-backend.h"
#include <map>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
struct Observer {
 int start=0,n=0,row=-1;std::string schedule;fs::path out;
 std::set<int> positions;std::map<std::string,int> seen;
 static bool call(ggml_tensor*t,bool ask,void*ptr){
  auto&o=*static_cast<Observer*>(ptr);
  static const std::set<std::string> names={"l_out-14","l_out-18","block_loop_reentry-48","r38_loop_delta","block_loop_exit-51"};
  std::string name=t->name;if(o.positions.empty()||!names.count(name))return false;
  if(ask)return true;
  need(t->type==GGML_TYPE_F32&&t->ne[0]==2048&&t->nb[0]==4&&t->ne[1]==o.n&&t->ne[2]==1&&t->ne[3]==1,"bridge tensor shape");
  int occurrence=o.seen[name]++;
  for(int j=0;j<o.n;j++)if(o.positions.count(o.start+j)){
   std::vector<float> v(2048);ggml_backend_tensor_get(t,v.data(),j*t->nb[1],v.size()*4);
   need(std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);}),"bridge finite");
   auto f=o.out/(std::to_string(o.row)+"-"+o.schedule+"-"+std::to_string(o.start+j)+"-"+name+"-"+std::to_string(occurrence)+".f32");
   need(!fs::exists(f),"duplicate capture");std::ofstream h(f,std::ios::binary);h.write((const char*)v.data(),v.size()*4);need(bool(h),"write");
  }
  return true;
 }
};
int main(int argc,char **argv) {
 try {
  need(argc==6,"model inputs output-dir expected-library full-context flag");
  Dl_info di{};need(dladdr(reinterpret_cast<void*>(&llama_decode),&di)!=0,"dladdr");
  need(fs::canonical(di.dli_fname)==fs::canonical(argv[4]),"wrong library");
  std::string mode=std::getenv("MT_R33_BLOCK_LOOP_MODE");
  need(mode=="off"||mode=="loop","mode");
  std::ifstream in(argv[2]);int nr;need(bool(in>>nr)&&nr==4,"inputs");
  need(fs::create_directory(argv[3]),"fresh outdir");
  ggml_backend_load_all();llama_backend_init();
  auto mp=llama_model_default_params();mp.n_gpu_layers=999;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.load_mtp=false;
  std::unique_ptr<llama_model,decltype(&llama_model_free)> m(llama_model_load_from_file(argv[1],mp),llama_model_free);
  need(bool(m)&&llama_model_n_layer(m.get())==(mode=="off"?48:52),"physical/logical slot count");
  int nv=llama_vocab_n_tokens(llama_model_get_vocab(m.get()));need(nv==120832,"vocab");
  Observer obs;obs.out=fs::path(argv[3])/"bridge";need(fs::create_directory(obs.out),"bridge dir");
  auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=32;cp.n_ubatch=32;cp.n_threads=8;cp.n_threads_batch=8;cp.n_seq_max=1;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.offload_kqv=true;cp.op_offload=true;cp.moe_cache_size=0;cp.cb_eval=Observer::call;cp.cb_eval_user_data=&obs;
  std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(m.get(),cp),llama_free);
  need(bool(ctx)&&llama_n_ctx(ctx.get())==2048,"ctx");
  auto mem=llama_get_memory(ctx.get());int pos=0;const float * v=nullptr;
  auto reset=[&](){llama_memory_clear(mem,true);pos=0;need(llama_memory_seq_pos_max(mem,0)==-1,"clear");};
  int current_row=-1;std::string current_schedule;std::set<int> capture;
  auto save=[&](int p,const float* logits){
    for(int j=0;j<nv;++j)need(std::isfinite(logits[j]),"finite");
    auto fpath=fs::path(argv[3])/(std::to_string(current_row)+"-"+current_schedule+"-"+std::to_string(p)+".f32");
    std::ofstream f(fpath,std::ios::binary);f.write((const char*)logits,nv*4);need(bool(f),"save");
  };
  auto decode=[&](const llama_token*ids,int n){
   auto b=llama_batch_init(n,0,1);b.n_tokens=n;
   int start=pos;
   for(int j=0;j<n;++j){b.token[j]=ids[j];b.pos[j]=pos+j;b.n_seq_id[j]=1;b.seq_id[j][0]=0;b.logits[j]=1;}
   obs.start=start;obs.n=n;obs.row=current_row;obs.schedule=current_schedule;obs.seen.clear();obs.positions.clear();
   if(current_row<4&&(current_schedule=="chunk"||current_schedule=="token"))for(int j=0;j<n;j++)if(capture.count(start+j))obs.positions.insert(start+j);
   std::cerr<<"R38_BRIDGE_BATCH "<<current_row<<" "<<current_schedule<<" "<<start<<" "<<n<<std::endl;
   int rc=llama_decode(ctx.get(),b);obs.positions.clear();llama_batch_free(b);need(rc==0,"decode");pos+=n;
   need(llama_memory_seq_pos_max(mem,0)==pos-1,"KV position");
   for(int j=0;j<n;++j)if(capture.count(start+j)){
     auto*logits=llama_get_logits_ith(ctx.get(),j);need(logits!=nullptr,"logits");save(start+j,logits);
   }
  };
  auto run=[&](const std::vector<llama_token>&ids,int start,int end,int chunk){
   need(pos==start&&start<end&&end<=(int)ids.size(),"position span");
   for(int i=start;i<end;){int n=std::min(chunk,end-i);decode(ids.data()+i,n);i+=n;}
  };
  std::vector<llama_token> first;
  for(int i=0;i<nr;++i){
   int row,n,np;need(bool(in>>row>>n>>np)&&row==i&&n>=8&&n<2048&&np>0&&np<=40,"input record");
   current_row=i;capture.clear();for(int j=0;j<np;++j){int p;need(bool(in>>p)&&p>=0&&p<n&&capture.insert(p).second,"position identity");}
   std::vector<llama_token> ids(n);for(auto&t:ids)need(bool(in>>t)&&t>=0&&t<nv,"token");
   if(i==0)first=ids;
   reset();current_schedule="chunk";run(ids,0,n,32);
   reset();current_schedule="token";run(ids,0,n,1);
   need(llama_memory_seq_rm(mem,0,n-4,-1),"rewind");pos=n-4;need(llama_memory_seq_pos_max(mem,0)==pos-1,"rewind position");
   current_schedule="rewind";run(ids,n-4,n,1);
   reset();current_schedule="reset";run(ids,0,n,32);
   std::cout<<"ROW "<<i<<" "<<n<<" "<<np<<" complete"<<std::endl;
  }
  std::string extra;need(!(in>>extra),"trailing input");
  if(std::stoi(argv[5])){
   reset();std::vector<llama_token> ids(2048);
   for(size_t j=0;j<ids.size();++j)ids[j]=first[j%first.size()];
   current_row=4;current_schedule="context";capture={2047};run(ids,0,2048,32);need(pos==2048,"full context");
   std::cout<<"MAX_CONTEXT 2048 complete"<<std::endl;
  }
  reset();ctx.reset();m.reset();llama_backend_free();
  std::cout<<"PASS"<<std::endl;return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
