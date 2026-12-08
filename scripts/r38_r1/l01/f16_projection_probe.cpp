// Exact original F16 projection weights, same F32 activation repeated.
// Compare native shapes 1,25,29 and fixed padded32, no model generation.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <fstream>
#include <vector>
#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <cstring>
#include <cmath>
#include <chrono>
namespace fs=std::filesystem;
void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
template<class T>std::vector<T> read(fs::path p,size_t n){
 std::vector<T> v(n);std::ifstream f(p,std::ios::binary);
 need(bool(f.read((char*)v.data(),n*sizeof(T)))&&f.peek()==EOF,"exact input bytes");return v;
}
int main(int argc,char**argv){
 try{
  need(argc==3,"input output dir");fs::path in(argv[1]),out(argv[2]);need(fs::create_directory(out),"fresh out");
  auto backend=ggml_backend_cuda_init(0);need(backend!=nullptr,"cuda backend");
  auto x=read<float>(in/"x.f32",2048);
  for(auto name:{"q","k","v"}){
   int m=std::string(name)=="q"?4096:512;auto w=read<ggml_fp16_t>(in/(std::string(name)+".f16"),2048*m);
   for(auto mode:{"default","f32_acc","f32_weight","padded32"}){
    for(int n:{1,25,29}){
     int cols=std::string(mode)=="padded32"?32:n;
     auto c=ggml_init({8*1024*1024,nullptr,true});need(c!=nullptr,"ctx");
     bool fw=std::string(mode)=="f32_weight";
     auto W=ggml_new_tensor_2d(c,fw?GGML_TYPE_F32:GGML_TYPE_F16,2048,m);
     auto X=ggml_new_tensor_2d(c,GGML_TYPE_F32,2048,cols);
     auto Y=ggml_mul_mat(c,W,X);
     if(std::string(mode)=="f32_acc")need(ggml_prec_set_acc(Y,GGML_PREC_F32),"acc flag");
     auto g=ggml_new_graph(c);ggml_build_forward_expand(g,Y);
     auto buf=ggml_backend_alloc_ctx_tensors(c,backend);need(buf!=nullptr,"buffer");
     if(fw){std::vector<float> wf(w.size());ggml_fp16_to_fp32_row(w.data(),wf.data(),w.size());ggml_backend_tensor_set(W,wf.data(),0,wf.size()*4);}
     else ggml_backend_tensor_set(W,w.data(),0,w.size()*2);
     // Zero padding after valid repeated input columns. Last valid column
     // matches actual final token position; no attention or routing here.
     std::vector<float> xx(2048*cols,0);
     for(int j=0;j<n;j++)std::memcpy(xx.data()+2048*j,x.data(),2048*4);
     ggml_backend_tensor_set(X,xx.data(),0,xx.size()*4);
     auto t=std::chrono::steady_clock::now();
     need(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS,"compute");
     ggml_backend_synchronize(backend);
     auto us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-t).count();
     std::vector<float> y(m);ggml_backend_tensor_get(Y,y.data(),(n-1)*m*4,m*4);
     for(float a:y)need(std::isfinite(a),"finite");
     std::ofstream f(out/(std::string(name)+"-"+mode+"-"+std::to_string(n)+".f32"),std::ios::binary);
     f.write((const char*)y.data(),m*4);need(bool(f),"write");
     std::cout<<name<<" "<<mode<<" "<<n<<" "<<cols<<" "<<us<<std::endl;
     ggml_backend_buffer_free(buf);ggml_free(c);
    }
   }
  }
  ggml_backend_free(backend);return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
