// I28: original incremental execution, one in-place token intervention.
// Diagnostic only. No weights or global decoding policy changes.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs=std::filesystem;
void need(bool v,const char*m){if(!v)throw std::runtime_error(m);}
struct Row{std::vector<llama_token> prompt,expected;int branch,forced;};
void run(llama_model *model,const Row &r,const fs::path &out){
 auto cp=llama_context_default_params();
 cp.n_ctx=2048;cp.n_batch=512;cp.n_ubatch=512;cp.n_threads=16;cp.n_threads_batch=16;cp.n_seq_max=1;
 cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.offload_kqv=true;cp.op_offload=true;cp.moe_cache_size=0;cp.kv_unified=false;
 std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model,cp),llama_free);
 need(bool(ctx),"context");
 need(llama_n_ctx(ctx.get())==2048&&llama_n_batch(ctx.get())==512&&llama_n_ubatch(ctx.get())==512,"context profile");
 auto vocab=llama_model_get_vocab(model);int nv=llama_vocab_n_tokens(vocab);need(nv==120832,"vocab");
 need(!fs::exists(out),"fresh output");std::ofstream o(out);need(bool(o),"output");
 o<<std::setprecision(17);
 int pos=0;const float *v=nullptr;
 auto decode=[&](const llama_token *ids,int n){
  auto b=llama_batch_init(n,0,1);b.n_tokens=n;
  for(int i=0;i<n;++i){b.token[i]=ids[i];b.pos[i]=pos+i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=(i==n-1);}
  int rc=llama_decode(ctx.get(),b);llama_batch_free(b);need(rc==0,"decode");
  pos+=n;need(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==pos-1,"KV position");
  v=llama_get_logits_ith(ctx.get(),-1);need(v,"logits");
 };
 // All original prompts fit one 512-token prefill. No appended student prefix.
 decode(r.prompt.data(),int(r.prompt.size()));
 int matched=0,interventions=0;bool mismatch=false,eos=false;
 std::vector<llama_token> generated;
 o<<"{\"steps\":[";
 for(int i=0;i<640;++i){
  int best=0,second=-1;
  for(int j=0;j<nv;++j){
   need(std::isfinite(v[j]),"nonfinite");
   if(j==0)continue;
   if(v[j]>v[best]){second=best;best=j;}else if(second<0||v[j]>v[second])second=j;
  }
  need(second>=0,"second");
  // Require original natural prefix AND original argmax at the branch.
  if(i<=r.branch && (i>=int(r.expected.size())||best!=r.expected[i])){mismatch=true;break;}
  int selected=best;bool override_here=(i==r.branch&&r.forced>=0);
  if(override_here){selected=r.forced;++interventions;}
  if(i)o<<",";
  o<<"{\"position\":"<<i<<",\"argmax\":"<<best<<",\"selected\":"<<selected<<",\"forced\":"<<(override_here?"true":"false")<<",\"selected_gap\":"<<double(v[best])-double(v[selected])<<",\"top2_gap\":"<<double(v[best])-double(v[second])<<"}";
  if(i==matched&&i<int(r.expected.size())&&selected==r.expected[i])++matched;
  generated.push_back(selected);
  if(llama_vocab_is_eog(vocab,selected)){eos=true;break;}
  if(i<639){llama_token token=selected;decode(&token,1);}
 }
 o<<"],\"matched\":"<<matched<<",\"expected_count\":"<<r.expected.size()<<",\"mismatch\":"<<(mismatch?"true":"false")<<",\"eos\":"<<(eos?"true":"false")<<",\"interventions\":"<<interventions<<",\"raw_tokens\":[";
 for(size_t i=0;i<generated.size();++i){if(i)o<<",";o<<generated[i];}
 o<<"]}\n";
 o.flush();need(bool(o),"terminal");std::cout<<"WITNESS "<<out.filename()<<" matched="<<matched<<"/"<<r.expected.size()<<" mismatch="<<mismatch<<std::endl;
}
int main(int argc,char **argv){
 try{
  need(argc==4,"usage: i28-incremental-branch MODEL INPUT OUTPUT_DIR");
  std::ifstream f(argv[2]);int n;need(bool(f>>n)&&n>=1&&n<=8,"row count");std::vector<Row> rows;
  for(int i=0;i<n;++i){
   int p,k,branch,forced;need(bool(f>>p>>k>>branch>>forced)&&p>0&&p<=512&&k>0&&k<=640&&p+640<=2048&&branch>=0&&branch<k&&forced>=-1&&forced<120832,"sizes");
   Row r;r.branch=branch;r.forced=forced;r.prompt.resize(p);r.expected.resize(k);
   for(auto *z:{&r.prompt,&r.expected})for(auto &t:*z)need(bool(f>>t)&&t>=0&&t<120832,"token");
   rows.push_back(std::move(r));
  }
  std::string extra;need(!(f>>extra),"trailing input");need(fs::create_directory(argv[3]),"fresh output dir");
  ggml_backend_load_all();llama_backend_init();
  auto mp=llama_model_default_params();mp.n_gpu_layers=99;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.check_tensors=false;mp.load_mtp=false;
  std::unique_ptr<llama_model,decltype(&llama_model_free)> m(llama_model_load_from_file(argv[1],mp),llama_model_free);
  need(bool(m)&&llama_model_n_layer(m.get())==48&&llama_model_n_embd(m.get())==2048,"model");
  for(size_t i=0;i<rows.size();++i)run(m.get(),rows[i],fs::path(argv[3])/(std::to_string(i)+".json"));
  m.reset();llama_backend_free();return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
