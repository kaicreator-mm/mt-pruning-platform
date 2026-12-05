// R32 isolated two-layer sidecar runtime feasibility probe, no weight mutation.
#include "observer-evidence-v3.hpp"
#include "llama.h"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
#include <tuple>
namespace fs=std::filesystem;
constexpr int H=2048;
void need(bool ok,const std::string &msg){if(!ok)throw std::runtime_error(msg);}
template<class T>T rd(std::ifstream &f){T v;f.read(reinterpret_cast<char*>(&v),sizeof(v));need(bool(f),"sidecar read");return v;}
template<class T>std::vector<T> rv(std::ifstream &f,size_t n){std::vector<T> v(n);f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T));need(bool(f),"sidecar vector");return v;}
template<class T>void wr(std::ofstream &o,T x){o.write(reinterpret_cast<const char*>(&x),sizeof(x));}
struct Expert{int rank;std::vector<float>w,v;};
struct Layer{
 int id;
 std::vector<int32_t> keep;std::vector<float> router,bias,gates;
 std::map<std::pair<int,int>,Expert> experts;
 explicit Layer(const fs::path&p){
  std::ifstream f(p,std::ios::binary);need(bool(f),"sidecar open");
  need(rd<uint32_t>(f)==0x52335343&&rd<uint32_t>(f)==1,"sidecar magic");
  id=rd<uint32_t>(f);need((id==18||id==22)&&rd<uint32_t>(f)==H,"sidecar layer");
  unsigned n=rd<uint32_t>(f);need(n>0&&n<=128,"sidecar record count");
  keep=rv<int32_t>(f,64);need(std::is_sorted(keep.begin(),keep.end())&&std::set<int32_t>(keep.begin(),keep.end()).size()==64&&keep.front()>=0&&keep.back()<128,"keep");
  router=rv<float>(f,128*H);bias=rv<float>(f,128);gates=rv<float>(f,6);
  for(float g:gates)need(std::isfinite(g)&&g>=0&&g<=1,"gate");
  for(unsigned i=0;i<n;++i){
   int d=rd<uint32_t>(f),e=rd<uint32_t>(f),r=rd<uint32_t>(f);
   need(d>=0&&d<=1&&e>=0&&e<128&&r>=1&&r<=16&&!std::binary_search(keep.begin(),keep.end(),e),"expert record");
   Expert z{r,rv<float>(f,H*r),rv<float>(f,H*r)};need(experts.emplace(std::make_pair(d,e),std::move(z)).second,"duplicate expert");
  }
  char c;need(!f.get(c)&&f.eof(),"sidecar trailing");
 }
};
struct Hook{
 const std::map<int,Layer>*layers;int dir=0,mode=0,nt=0,only_layer=0;bool active=false;
 Observer reader;std::string error;std::map<std::string,Captured> got;
 uint64_t positions=0,eligible=0,route_miss=0,missing_calls=0,supported_calls=0,patched=0;
 double max_sum_rel=0,max_delta_rel=0;
 static bool cb(ggml_tensor*t,bool ask,void*opaque) noexcept{
  auto &s=*static_cast<Hook*>(opaque);
  try{
   if(!s.active)return !ask;
   std::string n=t->name;auto q=n.rfind('-');if(q==std::string::npos)return !ask;
   auto suf=n.substr(q+1);if(suf!="18"&&suf!="22")return !ask;
   std::string tag=n.substr(0,q);
   if(tag!="ffn_norm"&&tag!="ffn_moe_topk"&&tag!="ffn_moe_weights_scaled"&&tag!="ffn_moe_weighted"&&tag!="ffn_moe_out")return !ask;
   if(ask)return true;
   need(!s.got.count(n),"duplicate "+n);auto c=s.reader.read(t);
   s.got.emplace(n,std::move(c));
   if(tag=="ffn_moe_out")s.apply(t,std::stoi(suf));
   return true;
  }catch(const std::exception&e){s.error=e.what();return false;}catch(...){s.error="hook error";return false;}
 }
 void apply(ggml_tensor*t,int l){
  const int mode=(only_layer&&l!=only_layer)?1:this->mode;
  auto &L=layers->at(l);auto suf="-"+std::to_string(l);
  const auto &h=got.at("ffn_norm"+suf),&ids=got.at("ffn_moe_topk"+suf),&w=got.at("ffn_moe_weights_scaled"+suf),&e=got.at("ffn_moe_weighted"+suf),&out=got.at("ffn_moe_out"+suf);
  need(h.shape==std::vector<int64_t>{H,nt,1,1}&&out.shape==h.shape,"hidden shape");
  need(ids.shape==std::vector<int64_t>{8,nt,1,1}&&ids.type==GGML_TYPE_I32&&w.shape==std::vector<int64_t>{1,8,nt,1}&&e.shape==std::vector<int64_t>{H,8,nt,1},"expert shape");
  need(t->type==GGML_TYPE_F32&&ggml_is_contiguous(t),"writable f32 contiguous output");
  std::vector<float> buf(out.values.begin(),out.values.end());
  for(int j=0;j<nt;++j){
   ++positions;const double *x=&h.values[j*H],*y=&out.values[j*H];
   double yn=0,xn=0,err=0,ws=0;std::array<int,128> ix{};ix.fill(-1);
   for(int k=0;k<8;++k){int id=ids.values[j*8+k];need(id>=0&&id<64&&ix[L.keep[id]]<0,"route ID");ix[L.keep[id]]=k;need(w.values[j*8+k]>0,"weight");ws+=w.values[j*8+k];}
   need(std::abs(ws-2.826)<1e-4,"weights sum");
   for(int a=0;a<H;++a){double z=0;for(int k=0;k<8;++k)z+=e.values[(j*8+k)*H+a];err+=(z-y[a])*(z-y[a]);yn+=y[a]*y[a];xn+=x[a]*x[a];}
   need(yn>0&&xn>0,"zero norm");yn=std::sqrt(yn);xn=std::sqrt(xn);
   double sumrel=std::sqrt(err)/yn;max_sum_rel=std::max(max_sum_rel,sumrel);need(sumrel<0.001,"weighted sum mismatch");
   std::array<double,128> p{},score{},sw{};std::array<int,128> order{};
   for(int k=0;k<128;++k){double z=0;for(int a=0;a<H;++a)z+=x[a]*L.router[k*H+a];p[k]=1./(1.+std::exp(-z));score[k]=p[k]+L.bias[k];order[k]=k;}
   std::partial_sort(order.begin(),order.begin()+8,order.end(),[&](int a,int b){return score[a]==score[b]?a<b:score[a]>score[b];});
   double den=0;for(int k=0;k<8;++k)den+=p[order[k]];need(den>0,"shadow norm");
   bool ok=true;for(int k=0;k<8;++k){int z=order[k];sw[z]=p[z]/den*2.826;if(std::binary_search(L.keep.begin(),L.keep.end(),z)&&ix[z]<0)ok=false;}
   if(!ok){++route_miss;continue;}++eligible;
   std::vector<double> delta(H,0.);
   if(mode==2||mode==3||mode==8){
    for(int k=0;k<8;++k){int z=L.keep[int(ids.values[j*8+k])];double r=sw[z]/w.values[j*8+k]-1.;for(int a=0;a<H;++a)delta[a]+=e.values[(j*8+k)*H+a]*r;}
   }
   for(int k=0;k<8;++k){int z=order[k];if(std::binary_search(L.keep.begin(),L.keep.end(),z))continue;++missing_calls;
    auto it=L.experts.find({dir,z});if(it==L.experts.end())continue;++supported_calls;
    if(mode!=3&&mode!=9)continue;
    auto &v=it->second;std::array<double,16> a{};
    for(int h=0;h<H;++h)for(int q=0;q<v.rank;++q)a[q]+=x[h]/xn*v.w[h*v.rank+q];
    for(int h=0;h<H;++h){double b=0;for(int q=0;q<v.rank;++q)b+=a[q]*v.v[h*v.rank+q];delta[h]+=sw[z]*yn*b;}
   }
   if(mode<2)continue;
   double gate=L.gates[(mode==2?4:0)+dir],dn=0;
   for(int a=0;a<H;++a){double z=gate*delta[a];need(std::isfinite(z),"delta finite");buf[j*H+a]=float(y[a]+z);dn+=z*z;}
   double rel=std::sqrt(dn)/yn;max_delta_rel=std::max(max_delta_rel,rel);need(rel<5.,"diagnostic correction norm");if(rel>1e-8)++patched;
  }
  if(mode>=2){
   ggml_backend_tensor_set(t,buf.data(),0,buf.size()*sizeof(float));
   // Verify the actual backend buffer changed before allowing downstream nodes.
   std::vector<float> check(buf.size());ggml_backend_tensor_get(t,check.data(),0,check.size()*sizeof(float));need(check==buf,"backend write verification");
  }
 }
};
// Free-generation experiment, paired no-hook/observe/reroute/joint.
#include <chrono>
struct Sample{int dir,witness;std::vector<llama_token> ids;};
void run(llama_model*m,const Sample&s,const std::map<int,Layer>&ls,int mode,const fs::path&path){
 Hook hook;hook.layers=&ls;hook.dir=s.dir;hook.mode=mode==4?1:mode>=8?mode:3;hook.only_layer=mode==6||mode>=8?18:mode==7?22:0;need(mode==4||mode==6||mode==8||mode==9,"term-only mode");
 auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=32;cp.n_ubatch=32;cp.n_threads=8;cp.n_threads_batch=8;cp.n_seq_max=1;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.offload_kqv=true;cp.op_offload=true;cp.moe_cache_size=0;
 if(mode){cp.cb_eval=Hook::cb;cp.cb_eval_user_data=&hook;}
 std::unique_ptr<llama_context,decltype(&llama_free)>ctx(llama_init_from_model(m,cp),llama_free);need(bool(ctx),"context");
 auto vocab=llama_model_get_vocab(m);int nv=llama_vocab_n_tokens(vocab);need(nv==120832,"vocab");
 need(!fs::exists(path),"fresh output");
 auto begin=std::chrono::steady_clock::now();int pos=0;const float*v=nullptr;
 auto decode=[&](const llama_token*ids,int n){
  hook.active=pos>=int(s.ids.size());hook.nt=n;hook.got.clear();hook.error.clear();auto b=llama_batch_init(n,0,1);b.n_tokens=n;
  for(int i=0;i<n;++i){b.token[i]=ids[i];b.pos[i]=pos+i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=1;}
  int rc=llama_decode(ctx.get(),b);llama_batch_free(b);need(rc==0&&hook.error.empty(),"decode "+hook.error);
  need(hook.got.size()==(hook.active?10u:0u),"phase hook inventory");pos+=n;
  need(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==pos-1,"KV position");
  v=llama_get_logits_ith(ctx.get(),n-1);need(v,"logits");for(int i=0;i<nv;++i)need(std::isfinite(v[i]),"logits finite");
 };
 for(int i=0;i<int(s.ids.size());){int n=std::min(32,int(s.ids.size())-i);decode(s.ids.data()+i,n);i+=n;}
 need(hook.positions==0&&hook.patched==0,"prefill must not read or patch");auto prefill=std::chrono::steady_clock::now();std::vector<llama_token> tokens;bool eos=false;
 for(int i=0;i<640;++i){
  llama_token t=std::max_element(v,v+nv)-v;tokens.push_back(t);
  if(llama_vocab_is_eog(vocab,t)){eos=true;break;}
  if(i+1<640)decode(&t,1);
 }
 need(hook.positions==2*(tokens.size()-1),"decode-only coverage");auto end=std::chrono::steady_clock::now();
 std::ofstream o(path);need(bool(o),"output");
 o<<"{\"mode\":"<<mode<<",\"direction\":"<<s.dir<<",\"finish\":\""<<(eos?"stop":"length")<<"\",\"prefill_ms\":"<<std::chrono::duration<double,std::milli>(prefill-begin).count()<<",\"decode_ms\":"<<std::chrono::duration<double,std::milli>(end-prefill).count()<<",\"positions\":"<<hook.positions<<",\"eligible\":"<<hook.eligible<<",\"route_miss\":"<<hook.route_miss<<",\"missing_calls\":"<<hook.missing_calls<<",\"supported_calls\":"<<hook.supported_calls<<",\"patched\":"<<hook.patched<<",\"sum_rel\":"<<hook.max_sum_rel<<",\"delta_rel\":"<<hook.max_delta_rel<<",\"raw_tokens\":[";
 for(size_t i=0;i<tokens.size();++i){if(i)o<<",";o<<tokens[i];}o<<"]}\n";o.flush();need(bool(o),"terminal");
 std::cout<<"COMPLETE "<<path.filename().string()<<" mode="<<mode<<" generated="<<tokens.size()<<" finish="<<(eos?"stop":"length")<<" patched="<<hook.patched<<" route_miss="<<hook.route_miss<<std::endl;
}
int main(int argc,char**argv){
 try{
  need(argc==5,"usage: shadow-decode-only model sidecar-dir inputs output-dir");std::map<int,Layer>ls;for(int l:{18,22})ls.emplace(std::piecewise_construct,std::forward_as_tuple(l),std::forward_as_tuple(fs::path(argv[2])/("layer-"+std::to_string(l)+".bin")));
  std::ifstream in(argv[3]);int n;need(bool(in>>n)&&n>=1&&n<=32,"sample count");std::vector<Sample>a;
  for(int i=0;i<n;++i){int d,p,w;need(bool(in>>d>>p>>w)&&d>=0&&d<=1&&p>=1&&p+640<=2048&&(w==0||w==1),"input");Sample s{d,w,std::vector<llama_token>(p)};for(auto&t:s.ids)need(bool(in>>t)&&t>=0&&t<120832,"token");a.push_back(std::move(s));}
  std::string extra;need(!(in>>extra),"trailing input");need(fs::create_directory(argv[4]),"fresh output dir");
  ggml_backend_load_all();llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=24;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.check_tensors=false;mp.load_mtp=false;
  std::unique_ptr<llama_model,decltype(&llama_model_free)>m(llama_model_load_from_file(argv[1],mp),llama_model_free);need(bool(m)&&llama_model_n_layer(m.get())==48&&llama_model_n_embd(m.get())==H,"profile");
  for(int i=0;i<n;++i){need(a[i].dir==0,"zh-my only");for(int mode:{4,6,8,9}){if(mode<8&&!a[i].witness)continue;run(m.get(),a[i],ls,mode,fs::path(argv[4])/(std::to_string(i)+"-"+std::to_string(mode)+".json"));}}
  m.reset();llama_backend_free();return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
