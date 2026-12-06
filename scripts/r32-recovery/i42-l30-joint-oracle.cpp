// I42: source-bound offline local oracle injection, not a deployable method.
#include "ggml.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>
#include <map>
#include <string>
#include <stdexcept>
#include <limits>
// Narrow reader: no generic tensor conversions, explicit strided F32/I32 read.
struct Captured {std::vector<int64_t> shape; ggml_type type; std::vector<double> values;};
struct Observer {
 Captured read(ggml_tensor*t) const {
  if(t->type!=GGML_TYPE_F32&&t->type!=GGML_TYPE_I32) throw std::runtime_error("unsupported capture dtype");
  Captured c; c.type=t->type;
  size_t count=1;for(int j=0;j<4;++j){if(t->ne[j]<=0)throw std::runtime_error("capture shape");c.shape.push_back(t->ne[j]);count*=size_t(t->ne[j]);}
  std::vector<unsigned char> raw(ggml_nbytes(t));ggml_backend_tensor_get(t,raw.data(),0,raw.size());
  c.values.reserve(count);
  for(int64_t a=0;a<t->ne[3];++a)for(int64_t b=0;b<t->ne[2];++b)for(int64_t d=0;d<t->ne[1];++d)for(int64_t e=0;e<t->ne[0];++e){
   size_t off=a*t->nb[3]+b*t->nb[2]+d*t->nb[1]+e*t->nb[0];
   if(off+4>raw.size())throw std::runtime_error("capture stride");
   double z;if(t->type==GGML_TYPE_F32){float v;std::memcpy(&v,raw.data()+off,4);z=v;}else{int32_t v;std::memcpy(&v,raw.data()+off,4);z=v;}
   if(!std::isfinite(z))throw std::runtime_error("capture finite");c.values.push_back(z);
  }return c;
 }
};
#include "llama.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <iomanip>
#include <dlfcn.h>
namespace fs=std::filesystem;
constexpr int H=2048,F=768;
void need(bool b,const std::string&s){if(!b)throw std::runtime_error(s);}
template<class T>T rd(std::ifstream&f){T x;f.read((char*)&x,sizeof x);need(bool(f),"read");return x;}
struct Vectors {
 std::vector<std::vector<float>> rows;
 Vectors(const char*p){std::ifstream f(p,std::ios::binary);need(rd<int>(f)==0x49343231&&rd<int>(f)==30&&rd<int>(f)==8&&rd<int>(f)==H,"sidecar header");
 for(int i=0;i<8;++i){std::vector<float> v(4*H);f.read((char*)v.data(),v.size()*4);need(bool(f),"vector read");for(float x:v)need(std::isfinite(x),"finite sidecar");rows.push_back(std::move(v));}need(f.peek()==EOF,"trailing");}
};
struct Hook{
 const std::vector<float>*ref=nullptr;int mode=0,nt=0,patches=0;bool active=false;double hidden_rel=0,out_rel=0,delta_rel=0,target_rel=0;
 Observer reader;std::map<std::string,Captured> got;std::string error;
 static bool cb(ggml_tensor*t,bool ask,void*o)noexcept{auto&s=*static_cast<Hook*>(o);
 try{if(!s.active)return !ask;std::string n=t->name;static std::set<std::string> names={"ffn_norm-30","ffn_moe_out-30"};
 if(!names.count(n))return !ask;if(ask)return true;need(!s.got.count(n),"duplicate");s.got.emplace(n,s.reader.read(t));if(n=="ffn_moe_out-30")s.apply(t);return true;
 }catch(const std::exception&e){s.error=e.what();return false;}catch(...){s.error="callback";return false;}}
 void apply(ggml_tensor*t){
 auto &h=got.at("ffn_norm-30"),&out=got.at("ffn_moe_out-30");
 need(h.shape==std::vector<int64_t>{H,nt,1,1}&&out.shape==h.shape,"hidden shape");need(t->type==GGML_TYPE_F32&&ggml_is_contiguous(t),"writable shape");
 int j=nt-1;auto x=&h.values[j*H];auto y=&out.values[j*H];auto &r=*ref;
 double hn=0,yn=0,he=0,ye=0,dn=0,an=0;
 for(int a=0;a<H;++a){hn+=double(r[a])*r[a];yn+=double(r[H+a])*r[H+a];he+=std::pow(x[a]-r[a],2);ye+=std::pow(y[a]-r[H+a],2);an+=y[a]*y[a];}
 need(hn>0&&yn>0&&an>0,"nonzero state");hidden_rel=std::sqrt(he/hn);out_rel=std::sqrt(ye/yn);
 need(hidden_rel<=.02&&out_rel<=.02,"recorded state mismatch");
 if(mode<2)return;
 int start=mode*H;std::vector<float>buf(out.values.begin(),out.values.end());double te=0,tn=0;
 for(int a=0;a<H;++a){double d=r[start+a];dn+=d*d;buf[j*H+a]=float(y[a]+d);need(std::isfinite(buf[j*H+a]),"finite output");double goal=double(r[H+a])+r[start+a];te+=std::pow(buf[j*H+a]-goal,2);tn+=goal*goal;}
 delta_rel=std::sqrt(dn/an);need(delta_rel<=2.0,"bounded delta");target_rel=std::sqrt(te/std::max(tn,1e-30));need(target_rel<=.05,"oracle target mismatch");
 ggml_backend_tensor_set(t,buf.data(),0,buf.size()*4);std::vector<float>check(buf.size());ggml_backend_tensor_get(t,check.data(),0,check.size()*4);need(check==buf,"write readback");++patches;
 }
};
struct Row{int correct,wrong;std::vector<llama_token>ids;};
void run(llama_model*m,const std::vector<float>&ref,const Row&r,int mode,const fs::path&out){
 Hook hook;hook.ref=&ref;hook.mode=mode;
 auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=32;cp.n_ubatch=32;cp.n_threads=8;cp.n_threads_batch=8;cp.n_seq_max=1;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;cp.offload_kqv=true;cp.op_offload=true;cp.moe_cache_size=0;
 if(mode){cp.cb_eval=Hook::cb;cp.cb_eval_user_data=&hook;}
 std::unique_ptr<llama_context,decltype(&llama_free)>ctx(llama_init_from_model(m,cp),llama_free);need(bool(ctx),"ctx");
 int pos=0;const float*v=nullptr;
 while(pos<int(r.ids.size())){int n=std::min(32,int(r.ids.size())-pos);hook.active=pos+n==int(r.ids.size());hook.nt=n;hook.got.clear();auto b=llama_batch_init(n,0,1);b.n_tokens=n;
 for(int j=0;j<n;++j){b.token[j]=r.ids[pos+j];b.pos[j]=pos+j;b.n_seq_id[j]=1;b.seq_id[j][0]=0;b.logits[j]=1;}
 int rc=llama_decode(ctx.get(),b);llama_batch_free(b);need(rc==0&&hook.error.empty(),"decode "+hook.error);need(hook.got.size()==(mode&&hook.active?2u:0u),"capture count");pos+=n;need(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==pos-1,"KV");v=llama_get_logits_ith(ctx.get(),n-1);need(v,"logits");}
 need(hook.patches==(mode>=2?1:0),"patch coverage");int nv=llama_vocab_n_tokens(llama_model_get_vocab(m));need(nv==120832,"vocab");for(int i=0;i<nv;++i)need(std::isfinite(v[i]),"nonfinite logits");
 std::ofstream raw(out.string()+".bin",std::ios::binary);raw.write((const char*)v,nv*4);need(bool(raw),"logit write");std::ofstream f(out.string()+".json");f<<std::setprecision(12)<<"{\"mode\":"<<mode<<",\"margin\":"<<double(v[r.correct])-v[r.wrong]<<",\"argmax\":"<<std::max_element(v,v+nv)-v<<",\"hidden_rel\":"<<hook.hidden_rel<<",\"out_rel\":"<<hook.out_rel<<",\"delta_rel\":"<<hook.delta_rel<<",\"target_rel\":"<<hook.target_rel<<",\"patches\":"<<hook.patches<<"}\n";need(bool(f),"receipt");}
int main(int argc,char**argv){try{need(argc==6,"model sidecar inputs out lib");Dl_info di{};need(dladdr(reinterpret_cast<void*>(&llama_decode),&di)&&fs::canonical(di.dli_fname)==fs::canonical(argv[5]),"loaded library");
 Vectors ex(argv[2]);std::ifstream f(argv[3]);int n;need(bool(f>>n)&&n==8,"sample count");std::vector<Row>rows;for(int i=0;i<n;++i){int len,c,w;need(bool(f>>len>>c>>w)&&len>0&&len<=512&&c>=0&&c<120832&&w>=0&&w<120832&&c!=w,"row");Row r{c,w,std::vector<llama_token>(len)};for(auto&t:r.ids)need(bool(f>>t)&&t>=0&&t<120832,"token");rows.push_back(r);}std::string extra;need(!(f>>extra),"trailing");need(fs::create_directory(argv[4]),"fresh out");
 ggml_backend_load_all();llama_backend_init();auto mp=llama_model_default_params();mp.n_gpu_layers=24;mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.check_tensors=false;mp.load_mtp=false;
 std::unique_ptr<llama_model,decltype(&llama_model_free)>m(llama_model_load_from_file(argv[1],mp),llama_model_free);need(bool(m)&&llama_model_n_layer(m.get())==48&&llama_model_n_embd(m.get())==H,"profile");
 for(int i=0;i<n;++i)for(int mode=0;mode<4;++mode){run(m.get(),ex.rows[i],rows[i],mode,fs::path(argv[4])/(std::to_string(i)+"-"+std::to_string(mode)));std::cout<<"COMPLETE "<<i<<" "<<mode<<std::endl;}
 m.reset();llama_backend_free();return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
