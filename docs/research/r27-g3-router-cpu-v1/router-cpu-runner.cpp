// Preparation only. Compile without R27_REVIEWED_CUDA_RUN to disable real loading.
#include "observer-evidence-v3.hpp"
#include "llama.h"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <memory>
#include <algorithm>
#include <array>
#include <set>
#include <iomanip>
#include <cstdlib>
namespace fs=std::filesystem;
void need(bool b,const char*m){if(!b)throw std::runtime_error(m);}
constexpr int layers=48,top=8,hidden=2048,chunk=64,forced=8,max_prompt=512;
const std::array<const char*,7> tags={"ffn_norm","ffn_moe_logits","ffn_moe_probs","ffn_moe_probs_biased","ffn_moe_topk","ffn_moe_weights_scaled","ffn_moe_out"};
using Mask=std::map<int,std::vector<int>>;
void check_mask(Mask const&m,int width){
 need(width==96||width==128,"width");need(m.size()==47,"mask layer count");
 for(int l=1;l<48;l++){
  auto const&v=m.at(l);need(int(v.size())==width&&std::is_sorted(v.begin(),v.end()),"mask shape");
  need(std::set<int>(v.begin(),v.end()).size()==v.size()&&v.front()>=0&&v.back()<128,"mask ids");
 }
}
void validate(Observer const&o,int nt,int width,Mask const&orig,Mask const&allowed){
 need(o.error.empty()&&o.tensors.size()==47*tags.size()+1,"complete trace inventory");
 size_t count=0;
 for(int l=0;l<48;l++){
  int n=l?7:1;
  for(int j=0;j<n;j++){
   auto const&c=o.tensors.at(std::string(tags[j])+"-"+std::to_string(l));
   int w=(j==0||j==6)?hidden:(j==4||j==5)?top:width;
   need(c.values.size()==size_t(w)*nt,"tensor token coverage");
   if(j==5)need(c.shape==std::vector<int64_t>{1,8,nt,1},"weight shape");
   else need(c.shape==std::vector<int64_t>{w,nt,1,1},"tensor shape");
   count+=c.values.size();need(count<=24*1024*1024,"cumulative trace cap");
   for(size_t i=0;i<c.values.size();i++){
    double v=c.values[i];bool intentional=(l>0&&j==3&&width==128&&!std::binary_search(allowed.at(l).begin(),allowed.at(l).end(),int(i%width)));
    if(intentional)need(v==-INFINITY,"removed selection bias must be -inf");
    else need(std::isfinite(v),"nonfinite trace");
   }
  }
  if(!l)continue;
  auto const&ids=o.tensors.at("ffn_moe_topk-"+std::to_string(l));
  auto const&w=o.tensors.at("ffn_moe_weights_scaled-"+std::to_string(l));
  need(ids.type==GGML_TYPE_I32,"route IDs type");
  for(int t=0;t<nt;t++){
   std::set<int> chosen;double sum=0;
   for(int k=0;k<top;k++){
    auto i=ids.values[t*top+k];need(i>=0&&i<width&&i==int(i),"local ID");
    auto id=orig.at(l).at(int(i));need(std::binary_search(allowed.at(l).begin(),allowed.at(l).end(),id)&&chosen.insert(id).second,"removed or duplicate ID");
    auto x=w.values[t*top+k];need(x>=0,"negative route weight");sum+=x;
   }
   need(std::abs(sum-2.826)<1e-5,"normalized weights");
  }
 }
}
Mask identity(int width){Mask m;for(int l=1;l<48;l++)for(int i=0;i<width;i++)m[l].push_back(i);return m;}
Observer fixture(int width){
 Observer o;for(int l=0;l<48;l++)for(int j=0;j<(l?7:1);j++){
  int w=(j==0||j==6)?hidden:(j==4||j==5)?top:width;
  Captured c{j==4?GGML_TYPE_I32:GGML_TYPE_F32,j==5?std::vector<int64_t>{1,8,1,1}:std::vector<int64_t>{w,1,1,1},std::vector<double>(w,0)};
  if(j==4)for(int k=0;k<8;k++)c.values[k]=k;
  if(j==5)for(auto&v:c.values)v=2.826/8;
  o.tensors.emplace(std::string(tags[j])+"-"+std::to_string(l),std::move(c));
 }return o;
}
void selftest(){
 static_assert((47*(2*hidden+3*128+2*top)+hidden)*chunk<=24*1024*1024,"capture budget");
 auto o=fixture(96);auto m=identity(96);check_mask(m,96);validate(o,1,96,m,m);
 int rejected=0;auto reject=[&](auto edit){auto b=o;edit(b);try{validate(b,1,96,m,m);}catch(std::exception const&){++rejected;return;}throw std::runtime_error("negative accepted");};
 reject([](auto&b){b.tensors.erase("ffn_moe_topk-47");});
 reject([](auto&b){b.tensors.at("ffn_moe_topk-1").values[0]=1;});
 reject([](auto&b){b.tensors.at("ffn_moe_topk-1").values[0]=96;});
 reject([](auto&b){b.tensors.at("ffn_moe_weights_scaled-2").values[0]=NAN;});
 reject([](auto&b){b.tensors.at("ffn_norm-3").values.pop_back();});
 reject([](auto&b){b.tensors.at("ffn_moe_probs_biased-5").values[0]=-INFINITY;});
 reject([](auto&b){b.tensors.at("ffn_moe_weights_scaled-2").values[0]=0;});
 need(rejected==7,"negative count");
 auto a=fixture(128);auto full=identity(128),keep=identity(96);
 for(int l=1;l<48;l++)for(int i=96;i<128;i++)a.tensors.at("ffn_moe_probs_biased-"+std::to_string(l)).values[i]=-INFINITY;
 validate(a,1,128,full,keep);
 std::cout<<"PASS_47_LAYER_SYNTHETIC_SCHEMA_AND_7_NEGATIVES; real execution disabled in preparation build\n";
}
#ifdef R27_REVIEWED_CUDA_RUN
// This path needs a separately reviewed outer launcher, actual admission receipt,
// immutable input digests, exclusive locks and a process-group timeout.
// PROSPECTIVE CUDA diagnostic only, not admitted. Exact first-40-layer expert CPU overrides.
// Input: width, prompt length, token IDs, eight teacher-forced tokens,
// then 47 rows of 96 kept original IDs. No text or automatic generation.
void mappings(std::ofstream& out,int step){
 std::ifstream f("/proc/self/maps");need(bool(f),"process maps");
 std::string line;std::set<std::string> paths;
 while(std::getline(f,line)){
  auto i=line.find('/');if(i==std::string::npos)continue;
  auto path=line.substr(i);
  // Only shared objects and executable file mappings; other model/file maps
  // are tracked separately by the outer source identity contract.
  if(path.find(".so")!=std::string::npos||line.find("r-xp")!=std::string::npos)paths.insert(path);
 }
 need(!paths.empty(),"empty maps");
 for(auto& p:paths)out<<"MAP\t"<<step<<"\t"<<p<<"\n";
}
void real(int argc,char**argv){
 need(argc==6,"real model input output observer(0/1)");bool observe=std::string(argv[5])=="1";need(observe||std::string(argv[5])=="0","observer mode");
 std::ifstream in(argv[3]);int width,n;need(bool(in>>width>>n)&&n>=1&&n<=max_prompt,"input header");
 std::vector<llama_token> ids(n+forced);for(auto&t:ids)need(bool(in>>t)&&t>=0,"token ID");
 Mask kept;for(int l=1;l<48;l++)for(int i=0;i<96;i++){int k;need(bool(in>>k),"mask input");kept[l].push_back(k);}
 std::string extra;need(!(in>>extra),"unexpected input");check_mask(kept,96);
 // width128 with mode 'full' uses unrestricted original; 'masked' uses kept.
 std::string pathmode=argv[1];need(pathmode=="full"||pathmode=="masked"||pathmode=="compact","path mode");
 need((pathmode=="compact"?96:128)==width,"path width");
 Mask orig=width==128?identity(128):kept;Mask allowed=pathmode=="full"?identity(128):kept;
 need(!fs::exists(argv[4])&&fs::create_directory(argv[4]),"new output only");
 ggml_backend_load_all();llama_backend_init();
 // Match the actual vendor --n-cpu-moe 40 implementation, including layer 0.
 auto* dev=ggml_backend_dev_by_name("CUDA0");need(dev,"exact CUDA0 device");
 std::array<ggml_backend_dev_t,2> devices={dev,nullptr};
 std::array<std::string,40> patterns;
 std::array<llama_model_tensor_buft_override,42> overrides{};
 for(int l=0;l<40;l++){
  patterns[l]="blk\\."+std::to_string(l)+"\\.ffn_(up|down|gate|gate_up)_(ch|)exps";
  overrides[l]={patterns[l].c_str(),ggml_backend_cpu_buffer_type()};
 }
 overrides[40]={R"(blk\.[0-9]+\.ffn_gate_inp\.weight$)",ggml_backend_cpu_buffer_type()};
 overrides[41]={nullptr,nullptr};
 auto mp=llama_model_default_params();mp.n_gpu_layers=99;mp.devices=devices.data();mp.main_gpu=0;
 mp.tensor_buft_overrides=overrides.data();mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.check_tensors=false;mp.load_mtp=false;
 auto* model=llama_model_load_from_file(argv[2],mp);need(model,"model load");
 need(llama_model_n_layer(model)==layers&&llama_model_n_embd(model)==hidden,"model profile");
 auto* vocab=llama_model_get_vocab(model);int nv=llama_vocab_n_tokens(vocab);need(nv==120832,"exact target vocab");
 for(auto t:ids)need(t<nv,"vocab range");
 for(int i=n;i<n+forced;i++)need(!llama_vocab_is_eog(vocab,ids[i]),"forced EOS");
 Observer ob;auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=chunk;cp.n_ubatch=chunk;cp.n_threads=8;cp.n_threads_batch=8;cp.n_seq_max=1;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.offload_kqv=true;cp.op_offload=true;cp.moe_cache_size=0;
 if(observe){cp.cb_eval=Observer::callback;cp.cb_eval_user_data=&ob;}
 auto* ctx=llama_init_from_model(model,cp);need(ctx,"context");
 auto meta_path=std::string(argv[4])+".native.tsv";
 need(!fs::exists(meta_path),"fresh metadata");
 std::ofstream meta(meta_path);need(bool(meta),"metadata");
 meta<<"HEADER\t"<<nv<<"\t"<<int(GGML_TYPE_F32)<<"\t"<<int(GGML_TYPE_F16)<<"\t"<<int(GGML_TYPE_I32)<<"\t"<<int(GGML_TYPE_BF16)<<"\t"<<width<<"\t"<<int(observe)<<"\n";
 mappings(meta,-1);
 int pos=0,step=0;
 while(pos<int(ids.size())){
  int count=pos<n?std::min(chunk,n-pos):1;
  ob.tensors.clear();ob.buffers.clear();ob.error.clear();
  auto batch=llama_batch_init(count,0,1);batch.n_tokens=count;
  for(int i=0;i<count;i++){batch.token[i]=ids[pos+i];batch.pos[i]=pos+i;batch.n_seq_id[i]=1;batch.seq_id[i][0]=0;batch.logits[i]=1;}
  int rc=llama_decode(ctx,batch);llama_batch_free(batch);need(rc==0&&ob.error.empty(),"decode");
  need(llama_memory_seq_pos_max(llama_get_memory(ctx),0)==pos+count-1,"KV position");
  if(observe)validate(ob,count,width,orig,allowed);
  meta<<"STEP\t"<<step<<"\t"<<pos<<"\t"<<count<<"\t"<<llama_memory_seq_pos_max(llama_get_memory(ctx),0)<<"\n";
  mappings(meta,step);
  for(auto& [name,buf]:ob.buffers)meta<<"BUFFER\t"<<step<<"\t"<<name<<"\t"<<buf<<"\n";
  meta.flush();need(bool(meta),"metadata write");
  auto fn=fs::path(argv[4])/("step-"+std::to_string(step)+".bin");
  std::ofstream out(fn,std::ios::binary);need(bool(out),"trace output");
  auto wr=[&](auto v){out.write(reinterpret_cast<const char*>(&v),sizeof(v));};
  wr(uint32_t(0x52323731));wr(int32_t(pos));wr(int32_t(count));wr(int32_t(nv));wr(int32_t(ob.tensors.size()));
  for(int i=0;i<count;i++){
   const float* v=llama_get_logits_ith(ctx,i);need(v,"missing logits");for(int j=0;j<nv;j++)need(std::isfinite(v[j]),"nonfinite logits");
   out.write(reinterpret_cast<const char*>(v),nv*sizeof(float));
  }
  for(auto const&[name,c]:ob.tensors){wr(uint32_t(name.size()));out.write(name.data(),name.size());wr(int32_t(c.type));for(auto d:c.shape)wr(d);wr(uint64_t(c.values.size()));out.write(reinterpret_cast<const char*>(c.values.data()),c.values.size()*sizeof(double));}
  out.flush();need(bool(out),"trace write");out.close();std::cout<<"STEP "<<step<<" POS "<<pos<<" TOKENS "<<count<<" CAPTURES "<<ob.tensors.size()<<"\n";pos+=count;step++;
 }
 meta<<"END\t"<<pos<<"\t"<<step<<"\n";meta.flush();need(bool(meta),"metadata end");meta.close();
 llama_free(ctx);llama_model_free(model);llama_backend_free();std::cout<<"TRAJECTORY_COMPLETE tokens="<<pos<<" steps="<<step<<"\n";
}
#endif
int main(int argc,char**argv){
 try{if(argc==2&&std::string(argv[1])=="--selftest"){selftest();return 0;}
#ifdef R27_REVIEWED_CUDA_RUN
 real(argc,argv);return 0;
#else
 throw std::runtime_error("REAL_EXECUTION_DISABLED: independent admission required");
#endif
 }catch(std::exception const&e){std::cerr<<e.what()<<"\n";return 1;}
}
