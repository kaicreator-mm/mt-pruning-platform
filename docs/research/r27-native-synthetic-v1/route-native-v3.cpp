// R27: synthetic router graph, using pinned GGML CPU/CUDA backend. No model files.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include <map>
#include <string>
// Exported by the exact pinned CUDA library; this checks eligibility, not actual fusion dispatch.
bool ggml_cuda_should_use_topk_moe(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *);
constexpr int K=8,T=64;
void validate_inputs(const std::vector<float>& logits,const std::vector<float>& bias,int width,const std::vector<int>& allowed){
 if(width<8 || (int)logits.size()!=width*T || (int)bias.size()!=width || allowed.size()<8)throw std::runtime_error("invalid dimensions/top8");
 std::vector<bool> keep(width,false);
 for(int i:allowed){if(i<0||i>=width||keep[i])throw std::runtime_error("invalid mapping");keep[i]=true;}
 for(float v:logits)if(!std::isfinite(v))throw std::runtime_error("nonfinite logits");
 for(int i=0;i<width;i++)if(keep[i]? !std::isfinite(bias[i]) : bias[i]!=-INFINITY)throw std::runtime_error("invalid selection bias");
}

void need(bool b,const char*m){if(!b)throw std::runtime_error(m);}
struct Output{std::vector<int32_t> ids;std::vector<float> weights;};
Output graph(ggml_backend_t be,const std::vector<float>& l,const std::vector<float>& b,int width){
 auto *ctx=ggml_init({ggml_tensor_overhead()*64+ggml_graph_overhead_custom(128,false),nullptr,true});
 need(ctx,"ctx");
 auto *logits=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,T);
 auto *bias=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,width);
 auto *prob=ggml_sigmoid(ctx,logits);
 auto *view=ggml_reshape_3d(ctx,prob,1,width,T);
 auto *selection=ggml_add(ctx,prob,bias);
 auto *ids=ggml_argsort_top_k(ctx,selection,K);
 auto *weights=ggml_get_rows(ctx,view,ids);
 auto *w2=ggml_reshape_2d(ctx,weights,K,T);
 auto *sum=ggml_clamp(ctx,ggml_sum_rows(ctx,w2),6.103515625e-5f,INFINITY);
 auto *norm=ggml_div(ctx,w2,sum);
 auto *scaled=ggml_scale(ctx,ggml_reshape_3d(ctx,norm,1,K,T),2.826f);
 ggml_set_output(ids);ggml_set_output(scaled);
 const bool eligible=ggml_cuda_should_use_topk_moe(prob,scaled,logits,ids);
 need(eligible==(width==128),"unexpected fusion eligibility");

 auto *g=ggml_new_graph_custom(ctx,128,false);
 // Arrange probability reshape before selection as in native routing graph.
 ggml_build_forward_expand(g,view);ggml_build_forward_expand(g,scaled);
 auto *buf=ggml_backend_alloc_ctx_tensors(ctx,be);need(buf,"allocate");
 ggml_backend_tensor_set(logits,l.data(),0,l.size()*sizeof(float));
 ggml_backend_tensor_set(bias,b.data(),0,b.size()*sizeof(float));
 need(ggml_backend_graph_compute(be,g)==GGML_STATUS_SUCCESS,"compute");
 Output out;out.ids.resize(K*T);out.weights.resize(K*T);
 for(int t=0;t<T;t++) ggml_backend_tensor_get(ids,out.ids.data()+t*K,t*ids->nb[1],K*sizeof(int32_t));
 for(int t=0;t<T;t++) ggml_backend_tensor_get(scaled,out.weights.data()+t*K,t*scaled->nb[2],K*sizeof(float));
 ggml_backend_buffer_free(buf);ggml_free(ctx);return out;
}
std::map<int,float> row(const Output& o,int t,const std::vector<int>& orig){
 std::map<int,float> r;float s=0;
 for(int j=0;j<K;j++){
  int id=o.ids[t*K+j];float w=o.weights[t*K+j];
  need(id>=0&&id<(int)orig.size(),"id range");need(std::isfinite(w)&&w>=0,"finite weight");
  need(r.emplace(orig[id],w).second,"duplicate route");s+=w;
 }
 need(std::abs(s-2.826f)<1e-5,"normalization");return r;
}
int main(int argc,char**argv){
 try{
 need(argc==3,"backend path/type");ggml_backend_load_all_from_path(argv[1]);
 std::string type=argv[2];auto be=ggml_backend_init_by_type(type=="cpu"?GGML_BACKEND_DEVICE_TYPE_CPU:GGML_BACKEND_DEVICE_TYPE_GPU,nullptr);need(be,"backend init");
 std::cerr<<"BACKEND "<<ggml_backend_name(be)<<"\n"<<"FUSION_ELIGIBILITY_CHECK width128=true width96=false (not dispatch)\n";
 std::vector<int> orig(128),kept;for(int i=0;i<128;i++){orig[i]=i;if(i%4!=1)kept.push_back(i);}need(kept.size()==96,"mask");
 std::mt19937 gen(270029);std::uniform_real_distribution<float> rand(-3,3);
 for(int mode=0;mode<4;mode++){
  std::vector<float> a(128*T),b(128),c(96*T),d(96);
  for(int i=0;i<128;i++)b[i]=(mode==0?rand(gen)*0.01f:0);
  for(int t=0;t<T;t++)for(int i=0;i<128;i++){
   float x=rand(gen);if(mode==1)x=0;else if(mode==2)x=std::round(x*2)/2;else if(mode==3)x=(i%16)*0.000001f;
   a[t*128+i]=x;
  }
  auto masked=b;for(int i=0;i<128;i++)if(i%4==1)masked[i]=-INFINITY;
  for(int i=0;i<96;i++){d[i]=b[kept[i]];for(int t=0;t<T;t++)c[t*96+i]=a[t*128+kept[i]];}
  std::vector<int> local(96);for(int i=0;i<96;i++)local[i]=i;
  validate_inputs(a,masked,128,kept);validate_inputs(c,d,96,local);
  if(mode==0){
   int rejected=0;
   auto reject=[&](auto fn){try{fn();}catch(std::runtime_error const&){rejected++;return;}throw std::runtime_error("negative accepted");};
   auto wrong=masked;wrong[1]=0;reject([&]{validate_inputs(a,wrong,128,kept);});
   wrong=masked;wrong[0]=NAN;reject([&]{validate_inputs(a,wrong,128,kept);});
   wrong=masked;wrong[0]=-INFINITY;reject([&]{validate_inputs(a,wrong,128,kept);});
   auto bad=a;bad[0]=NAN;reject([&]{validate_inputs(bad,masked,128,kept);});
   auto dup=kept;dup[1]=dup[0];reject([&]{validate_inputs(a,masked,128,dup);});
   auto shortmask=kept;shortmask.resize(7);reject([&]{validate_inputs(a,masked,128,shortmask);});
   need(rejected==6,"negative count");std::cerr<<"NEGATIVE_PREFLIGHTS_REJECTED 6\n";
  }
  auto f=graph(be,a,masked,128),p=graph(be,c,d,96),repeat=graph(be,a,masked,128);
  need(f.ids==repeat.ids&&f.weights==repeat.weights,"determinism");
  int setdiff=0,orderdiff=0,invalid=0,oraclebad=0;float maxw=0,oracleerr=0;
  for(int t=0;t<T;t++){
   auto x=row(f,t,orig),y=row(p,t,kept);
   for(auto [id,w]:x)if(id%4==1)invalid++;
   bool same=x.size()==y.size();for(auto [id,w]:x){if(!y.count(id))same=false;else maxw=std::max(maxw,std::abs(w-y.at(id)));}
   if(!same)setdiff++;
   bool order=false;for(int j=0;j<K;j++)if(f.ids[t*K+j]!=kept[p.ids[t*K+j]])order=true;orderdiff+=order;
   // independent host oracle: selected retained IDs must be >= all unselected scores within FP32 uncertainty.
   auto score=[&](int i){return 1.0f/(1.0f+std::exp(-a[t*128+i]));};
   for(auto const& r:{x,y}){
    float minsel=INFINITY,maxoutside=-INFINITY,den=0;
    for(auto [id,w]:r){minsel=std::min(minsel,score(id)+b[id]);den+=score(id);}
    for(int id:kept)if(!r.count(id))maxoutside=std::max(maxoutside,score(id)+b[id]);
    if(maxoutside-minsel>1e-6f)oraclebad++;
    for(auto [id,w]:r)oracleerr=std::max(oracleerr,std::abs(w-score(id)/den*2.826f));
   }
  }
  std::cout<<"{\"mode\":"<<mode<<",\"rows\":"<<T<<",\"route_set_mismatches\":"<<setdiff<<",\"route_order_mismatches\":"<<orderdiff<<",\"removed_expert_selections\":"<<invalid<<",\"oracle_rank_violations\":"<<oraclebad<<",\"id_aligned_common_weight_max_abs\":"<<maxw<<",\"oracle_weight_max_abs\":"<<oracleerr<<"}"<<std::endl;
  need(invalid==0&&oraclebad==0&&oracleerr<=1e-6f,"router invariant");
 }
 ggml_backend_free(be);return 0;
 }catch(std::exception const&e){std::cerr<<e.what()<<"\n";return 1;}
}
