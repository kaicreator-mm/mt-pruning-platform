// Actual pinned GGML scheduler callback; no model loading.
#include "observer.hpp"
#include "ggml-alloc.h"
#include <iostream>
#include <algorithm>
void need(bool v,const char*m){if(!v)throw std::runtime_error(m);}
struct Result{std::vector<double> weights,ids;Observer trace;};
Result run(ggml_backend_t be,int width,bool observe){
 auto* ctx=ggml_init({ggml_tensor_overhead()*64+ggml_graph_overhead_custom(128,false),nullptr,true});
 need(ctx,"ctx");
 auto* logits=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,4);
 auto* bias=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,width);
 ggml_set_input(logits);ggml_set_input(bias);
 auto* probs=ggml_sigmoid(ctx,logits);
 auto* v=ggml_reshape_3d(ctx,probs,1,width,4);
 auto* scores=ggml_add(ctx,probs,bias);
 auto* ids=ggml_argsort_top_k(ctx,scores,8);
 auto* weights=ggml_get_rows(ctx,v,ids);
 auto* w2=ggml_reshape_2d(ctx,weights,8,4);
 auto* norm=ggml_div(ctx,w2,ggml_clamp(ctx,ggml_sum_rows(ctx,w2),6.103515625e-5f,INFINITY));
 auto* out=ggml_scale(ctx,ggml_reshape_3d(ctx,norm,1,8,4),2.826f);
 ggml_set_name(probs,"ffn_moe_probs-1");ggml_set_name(scores,"ffn_moe_probs_biased-1");
 ggml_set_name(ids,"ffn_moe_topk-1");ggml_set_name(out,"ffn_moe_weights_scaled-1");
 ggml_set_output(ids);ggml_set_output(out);
 auto* g=ggml_new_graph_custom(ctx,128,false);
 ggml_build_forward_expand(g,v);ggml_build_forward_expand(g,out);
 bool gpu=ggml_backend_dev_type(ggml_backend_get_device(be))!=GGML_BACKEND_DEVICE_TYPE_CPU;
 auto cpu=gpu?ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU,nullptr):be;need(cpu,"CPU fallback");
 ggml_backend_t backends[2]={be,cpu};
 auto* sched=ggml_backend_sched_new(backends,nullptr,gpu?2:1,128,false,false);need(sched,"scheduler");
 for(auto* t:{probs,scores,ids,out})ggml_backend_sched_set_tensor_backend(sched,t,be);
 Result r;
 if(observe)ggml_backend_sched_set_eval_callback(sched,Observer::callback,&r.trace);
 need(ggml_backend_sched_alloc_graph(sched,g),"allocate graph");
 std::vector<float> a(width*4),b(width,0);
 for(int t=0;t<4;t++)for(int i=0;i<width;i++)a[t*width+i]=float((i*31+t*19)%width)/width;
 for(int i=0;i<width;i++)if(i%4==1)b[i]=-INFINITY;
 ggml_backend_tensor_set(logits,a.data(),0,a.size()*4);ggml_backend_tensor_set(bias,b.data(),0,b.size()*4);
 need(ggml_backend_sched_graph_compute(sched,g)==GGML_STATUS_SUCCESS,"compute");
 for(auto* t:{probs,scores,ids,out})need(ggml_backend_sched_get_tensor_backend(sched,t)==be,"unexpected route placement");
 need(r.trace.error.empty(),"observer error");
 r.weights=r.trace.read(out).values;r.ids=r.trace.read(ids).values;
 ggml_backend_sched_free(sched);if(gpu)ggml_backend_free(cpu);ggml_free(ctx);return r;
}
int main(int argc,char**argv){
 try{
 need(argc==3,"args");ggml_backend_load_all_from_path(argv[1]);
 auto be=ggml_backend_init_by_type(std::string(argv[2])=="cpu"?GGML_BACKEND_DEVICE_TYPE_CPU:GGML_BACKEND_DEVICE_TYPE_GPU,nullptr);need(be,"backend");
 for(int n:{128,96}){
  auto a=run(be,n,false),b=run(be,n,true);
  need(b.trace.tensors.count("ffn_moe_topk-1")==1 && b.trace.tensors.count("ffn_moe_weights_scaled-1")==1,"missing trace");
  need(b.ids==b.trace.tensors.at("ffn_moe_topk-1").values && b.weights==b.trace.tensors.at("ffn_moe_weights_scaled-1").values,"trace vs final");
  bool eq=a.ids==b.ids;double err=0;
  for(size_t i=0;i<a.weights.size();++i)err=std::max(err,std::abs(a.weights[i]-b.weights[i]));
  std::cout<<"{\"width\":"<<n<<",\"backend\":\""<<ggml_backend_name(be)<<"\",\"captured\":"<<b.trace.tensors.size()<<",\"ids_equal\":"<<(eq?"true":"false")<<",\"weight_max_abs\":"<<err<<"}"<<std::endl;
 }
 ggml_backend_free(be);return 0;
 }catch(std::exception const&e){std::cerr<<e.what()<<std::endl;return 1;}
}
