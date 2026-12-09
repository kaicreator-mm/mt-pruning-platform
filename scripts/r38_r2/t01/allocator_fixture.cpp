// Non-model allocation fixtures. No weights from Hy-MT3, no model execution.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <dlfcn.h>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <cstdint>
#include <string>
namespace fs=std::filesystem;
void need(bool v,const char *m){if(!v)throw std::runtime_error(m);}
struct G {
 ggml_context *ctx;ggml_cgraph *graph;ggml_tensor *norm,*gate,*up,*glu;
 G(ggml_tensor *x,ggml_tensor *scale,ggml_tensor *wg,ggml_tensor *wu,bool target,bool longlife){
  ctx=ggml_init({2<<20,nullptr,true});need(ctx!=nullptr,"ctx");
  norm=ggml_mul(ctx,x,scale);ggml_set_name(norm,target?"ffn_norm-47":"ffn_norm-46");
  gate=ggml_mul_mat(ctx,wg,norm);ggml_set_name(gate,target?"ffn_gate-47":"ffn_gate-46");
  up=ggml_mul_mat(ctx,wu,norm);ggml_set_name(up,target?"ffn_up-47":"ffn_up-46");
  glu=ggml_swiglu_split(ctx,gate,up);ggml_set_name(glu,target?"ffn_swiglu-47":"ffn_swiglu-46");
  graph=ggml_new_graph_custom(ctx,128,false);
  ggml_build_forward_expand(graph,glu);
  if(longlife)ggml_build_forward_expand(graph,ggml_sum(ctx,norm));
  int i=-1;for(int j=0;j<ggml_graph_n_nodes(graph);++j)if(ggml_graph_node(graph,j)==gate)i=j;
  need(i>=0 && ggml_graph_node(graph,i+1)==up && ggml_graph_node(graph,i+2)==glu,"adjacent exact triple");
 }
 ~G(){ggml_free(ctx);}
};
bool overlap(ggml_tensor*a,ggml_tensor*b){
 need(a->data&&b->data&&a->buffer&&b->buffer,"allocated");
 auto x=(uintptr_t)a->data,y=(uintptr_t)b->data;
 auto an=ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(a->buffer),a),bn=ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(b->buffer),b);
 return x<=y?y-x<an:x-y<bn;
}
void run(ggml_backend_buffer_type_t bt,const char*name,bool target,bool longlife,int batch,bool f32,bool sched){
 auto wc=ggml_init({2<<20,nullptr,true});need(wc!=nullptr,"weights ctx");
 auto x=ggml_new_tensor_2d(wc,GGML_TYPE_F32,2048,batch);
 auto sc=ggml_new_tensor_1d(wc,GGML_TYPE_F32,2048);
 auto wg=ggml_new_tensor_2d(wc,f32?GGML_TYPE_F32:GGML_TYPE_F16,2048,768);
 auto wu=ggml_new_tensor_2d(wc,f32?GGML_TYPE_F32:GGML_TYPE_F16,2048,768);
 auto wb=ggml_backend_alloc_ctx_tensors_from_buft(wc,bt);need(wb!=nullptr,"external tensors");
 bool host=ggml_backend_buft_is_host(bt);
 if(!sched){
  auto a=ggml_gallocr_new(bt);need(a!=nullptr,"galloc");
  {G g(x,sc,wg,wu,target,longlife);need(ggml_gallocr_reserve(a,g.graph),"reserve");need(ggml_gallocr_alloc_graph(a,g.graph),"alloc");
   std::cout<<name<<" reserve "<<overlap(g.norm,g.glu)<<" "<<ggml_gallocr_get_buffer_size(a,0)<<std::endl;}
  {G g(x,sc,wg,wu,target,longlife);need(ggml_gallocr_alloc_graph(a,g.graph),"reuse");
   std::cout<<name<<" reuse "<<overlap(g.norm,g.glu)<<" "<<ggml_gallocr_get_buffer_size(a,0)<<std::endl;}
  ggml_gallocr_free(a);
 }else{
  need(!host,"cuda sched");
  auto gpu=ggml_backend_cuda_init(0);auto cpu=ggml_backend_cpu_init();need(gpu&&cpu,"backends");
  ggml_backend_t bs[]={gpu,cpu};auto s=ggml_backend_sched_new(bs,nullptr,2,128,false,true);need(s,"scheduler");
  for(int n=0;n<2;++n){G g(x,sc,wg,wu,target,longlife);
   for(int j=0;j<ggml_graph_n_nodes(g.graph);++j)ggml_backend_sched_set_tensor_backend(s,ggml_graph_node(g.graph,j),gpu);
   if(n==0)need(ggml_backend_sched_reserve(s,g.graph),"sched reserve");
   need(ggml_backend_sched_alloc_graph(s,g.graph),"sched alloc");
   std::cout<<name<<(n?" reuse ":" reserve ")<<overlap(g.norm,g.glu)<<" "<<ggml_backend_sched_get_buffer_size(s,gpu)<<std::endl;
   ggml_backend_sched_reset(s);
  }
  ggml_backend_sched_free(s);ggml_backend_free(cpu);ggml_backend_free(gpu);
 }
 ggml_backend_buffer_free(wb);ggml_free(wc);
}
int main(int argc,char**argv){
 try{
 need(argc==2,"expected library path");
 Dl_info i{};auto f=dlsym(RTLD_DEFAULT,"ggml_gallocr_reserve");need(f&&dladdr(f,&i),"dladdr");need(fs::canonical(i.dli_fname)==fs::canonical(argv[1]),"base library identity");
 auto cuda=ggml_backend_cuda_buffer_type(0);need(cuda,"cuda buft");
 run(cuda,"target",true,false,1,false,false);
 run(cuda,"other_layer",false,false,1,false,false);
 run(cuda,"extra_consumer",true,true,1,false,false);
 run(cuda,"multi_token",true,false,2,false,false);
 run(cuda,"f32_weights",true,false,1,true,false);
 run(ggml_backend_cpu_buffer_type(),"cpu",true,false,1,false,false);
 run(cuda,"scheduler_target",true,false,1,false,true);
 run(cuda,"scheduler_other",false,false,1,false,true);
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
