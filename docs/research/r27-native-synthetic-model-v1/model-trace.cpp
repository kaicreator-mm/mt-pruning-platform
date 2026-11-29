// Synthetic HY-V3 model integration test ONLY. No real model admission.
#include "llama.h"
#include "observer.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <filesystem>
#include <iomanip>
#include <limits>
void need(bool v,const char*m){if(!v)throw std::runtime_error(m);}
struct Step {
 std::vector<float> logits;
 std::map<std::string,Captured> trace;
};
std::string escape(const std::string& s){need(s.find_first_of("\"\\\r\n")==std::string::npos,"unsafe name");return "\""+s+"\"";}
std::vector<Step> run(llama_model* model,bool observed,int width,int layers,const std::vector<llama_token>& tokens,bool masked){
 Observer obs;
 auto cp=llama_context_default_params();cp.n_ctx=128;cp.n_batch=32;cp.n_ubatch=32;cp.n_outputs_max=32;cp.n_seq_max=1;cp.n_threads=4;cp.n_threads_batch=4;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.embeddings=false;
 if(observed){cp.cb_eval=Observer::callback;cp.cb_eval_user_data=&obs;}
 std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model,cp),llama_free);need(bool(ctx),"context");
 const int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
 std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()),llama_batch_ext_free);need(bool(batch),"batch");
 std::vector<Step> result;
 for(int start=0;start<(int)tokens.size();){
  const int count=start==0?4:1;obs.tensors.clear();obs.error.clear();llama_batch_ext_clear(batch.get());
  for(int j=0;j<count;j++){
   need(tokens[start+j]>=0&&tokens[start+j]<vocab,"token ID");
   auto i=llama_batch_ext_add_token(batch.get(),0,tokens[start+j]);need(i==j,"batch add");llama_pos pos=start+j;
   need(llama_batch_ext_set_pos(batch.get(),i,&pos)&&llama_batch_ext_set_output_logits(batch.get(),i,true),"batch position/output");
  }
  need(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get())==0,"decode");
  need(obs.error.empty(),"observer error");
  need(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==start+count-1,"KV position coverage");
  Step s;
  for(int j=0;j<count;j++){
   auto* p=llama_get_logits_ith(ctx.get(),j);need(p,"logits");
   for(int k=0;k<vocab;k++){need(std::isfinite(p[k]),"nonfinite logits");s.logits.push_back(p[k]);}
  }
  if(observed){
   std::set<std::string> expected;
   for(int l=0;l<layers;l++)expected.insert("ffn_norm-"+std::to_string(l));
   for(int l=1;l<layers;l++)for(auto* n:{"ffn_moe_logits","ffn_moe_probs","ffn_moe_probs_biased","ffn_moe_topk","ffn_moe_weights_scaled","ffn_moe_out"})expected.insert(std::string(n)+"-"+std::to_string(l));
   need(obs.tensors.size()==expected.size(),"missing/extra trace");
   size_t cumulative=0;
   for(auto& name:expected){
    need(obs.tensors.count(name)==1,"missing trace name");auto const& x=obs.tensors.at(name);
    cumulative+=x.values.size();need(cumulative<=2*1024*1024,"step capture bound");
    int dim=name.rfind("ffn_moe_weights_scaled-",0)==0?2:1;
    need(x.shape[dim]==count,"trace token count");
    if(name.rfind("ffn_moe_topk-",0)==0){need(x.shape[0]==8&&x.type==GGML_TYPE_I32,"topk shape");for(int j=0;j<count;j++){std::set<int> ids;for(int k=0;k<8;k++){int e=int(x.values[j*8+k]);need(e>=0&&e<width&&ids.insert(e).second,"invalid/duplicate ID");}}}
    if(name.rfind("ffn_moe_probs-",0)==0||name.rfind("ffn_moe_logits-",0)==0||name.rfind("ffn_moe_probs_biased-",0)==0)need(x.shape[0]==width,"router width");
    for(double v:x.values)need(std::isfinite(v)||(masked&&name.rfind("ffn_moe_probs_biased-",0)==0&&v==-INFINITY),"nonfinite capture");
   }
   s.trace=std::move(obs.tensors);
  }
  result.push_back(std::move(s));start+=count;
 }
 need(result.size()==9,"step coverage");return result;
}
int main(int argc,char** argv){
 try{
 need(argc==5,"usage: model-trace <synthetic.gguf> <cpu|gpu> <width> <full|masked>");
 std::filesystem::path p=argv[1];need(std::filesystem::is_regular_file(p)&&std::filesystem::file_size(p)<128*1024*1024,"synthetic-only size gate");
 int width=std::stoi(argv[3]);need(width==128||width==96,"expert width");bool masked=std::string(argv[4])=="masked";
 llama_backend_init();
 auto mp=llama_model_default_params();mp.n_gpu_layers=std::string(argv[2])=="gpu"?99:0;mp.check_tensors=false;
 std::unique_ptr<llama_model,decltype(&llama_model_free)> m(llama_model_load_from_file(p.c_str(),mp),llama_model_free);need(bool(m),"load model");
 need(llama_model_n_layer(m.get())==3,"synthetic layer count");
 char arch[128];need(llama_model_meta_val_str(m.get(),"general.architecture",arch,sizeof arch)>0 && std::string(arch)=="hy-v3","arch");
 std::vector<llama_token> ids={120000,11,21,35,41,51,61,71,81,91,101,111};
 auto a=run(m.get(),false,width,3,ids,masked),b=run(m.get(),true,width,3,ids,masked);
 double diff=0;bool argmax=true;size_t rows=0,values=0,trace_count=0;
 int vocab=llama_vocab_n_tokens(llama_model_get_vocab(m.get()));
 for(size_t i=0;i<a.size();i++){
  need(a[i].logits.size()==b[i].logits.size(),"logit size");auto& x=a[i].logits;auto& y=b[i].logits;
  for(size_t k=0;k<x.size();k++)diff=std::max(diff,std::abs(double(x[k])-y[k]));
  for(size_t j=0;j<x.size();j+=vocab){rows++;argmax&=(std::max_element(x.begin()+j,x.begin()+j+vocab)-(x.begin()+j)==std::max_element(y.begin()+j,y.begin()+j+vocab)-(y.begin()+j));}
  for(auto& [name,t]:b[i].trace){trace_count++;values+=t.values.size();
   // Full traces are emitted with tensor shapes; JSON uses string -inf only for intentional bias.
   std::cout<<"{\"step\":"<<i<<",\"name\":"<<escape(name)<<",\"shape\":[";
   for(size_t j=0;j<t.shape.size();j++){if(j)std::cout<<",";std::cout<<t.shape[j];}
   std::cout<<"],\"values\":[";
   for(size_t j=0;j<t.values.size();j++){if(j)std::cout<<",";if(std::isinf(t.values[j]))std::cout<<"\"-inf\"";else std::cout<<std::setprecision(9)<<t.values[j];}
   std::cout<<"]}"<<std::endl;
  }
 }
 std::cout<<"{\"status\":\"SYNTHETIC_MODEL_OBSERVER_TEST\",\"width\":"<<width<<",\"rows\":"<<rows<<",\"steps\":"<<a.size()<<",\"trace_tensors\":"<<trace_count<<",\"trace_values\":"<<values<<",\"logit_max_abs\":"<<diff<<",\"argmax_equal\":"<<(argmax?"true":"false")<<"}"<<std::endl;
 // Retain full final output logits in binary for cross-artifact comparisons.
 std::ofstream f(std::string(argv[1])+"."+argv[2]+".logits.bin",std::ios::binary|std::ios::out);need(bool(f),"logits file");
 for(auto& x:b)f.write(reinterpret_cast<const char*>(x.logits.data()),x.logits.size()*sizeof(float));need(bool(f),"logits write");f.close();
 m.reset();llama_backend_free();return 0;
 }catch(std::exception const&e){std::cerr<<e.what()<<"\n";return 1;}
}
