#pragma once
// R27 diagnostic observer. Synthetic scheduler tests only at this stage.
#include "ggml.h"
#include "ggml-backend.h"
#include <map>
#include <vector>
#include <string>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <cmath>
#include <limits>
struct Captured {
 ggml_type type;
 std::vector<int64_t> shape;
 std::vector<double> values;
};
struct Observer {
 std::map<std::string,Captured> tensors;
 std::string error;
 std::map<std::string,std::string> buffers;
 size_t element_limit=2*1024*1024;
 size_t cumulative_limit=24*1024*1024;
 static bool wanted(std::string const& n) {
  for(auto const* s:{"ffn_norm","ffn_moe_logits","ffn_moe_probs","ffn_moe_probs_biased","ffn_moe_topk","ffn_moe_weights_scaled","ffn_moe_out"})
   if(n.rfind(std::string(s)+"-",0)==0) {
    auto layer=n.substr(std::strlen(s)+1);
    if(!layer.empty() && layer.find_first_not_of("0123456789")==std::string::npos)return true;
   }
  return false;
 }
 Captured read(ggml_tensor* t){
  if(ggml_nelements(t)<=0||uint64_t(ggml_nelements(t))>element_limit)throw std::runtime_error("capture limit");
  Captured c{t->type,{t->ne[0],t->ne[1],t->ne[2],t->ne[3]},{}};
  size_t sz=ggml_type_size(t->type);
  if((t->type!=GGML_TYPE_I32 && t->type!=GGML_TYPE_F32 && t->type!=GGML_TYPE_F16 && t->type!=GGML_TYPE_BF16)||t->nb[0]!=sz)throw std::runtime_error("unsupported layout");
  std::vector<unsigned char> row(size_t(t->ne[0])*sz);
  for(int64_t d=0;d<t->ne[3];++d)for(int64_t z=0;z<t->ne[2];++z)for(int64_t y=0;y<t->ne[1];++y){
   ggml_backend_tensor_get(t,row.data(),d*t->nb[3]+z*t->nb[2]+y*t->nb[1],row.size());
   for(int64_t x=0;x<t->ne[0];++x){
    auto p=row.data()+x*sz;double v;
    if(t->type==GGML_TYPE_I32){int32_t i;std::memcpy(&i,p,4);v=i;}
    else if(t->type==GGML_TYPE_F32){float f;std::memcpy(&f,p,4);v=f;}
    else if(t->type==GGML_TYPE_F16){ggml_fp16_t h;std::memcpy(&h,p,2);v=ggml_fp16_to_fp32(h);}
    else {ggml_bf16_t h;std::memcpy(&h,p,2);v=ggml_bf16_to_fp32(h);}
    c.values.push_back(v);
   }
  }
  return c;
 }
 static bool callback(ggml_tensor* t,bool ask,void* opaque) noexcept {
  auto& s=*static_cast<Observer*>(opaque);
  try{
   std::string n=t->name;
   if(ask)return wanted(n);
   if(!wanted(n))return true;
   if(s.tensors.count(n))throw std::runtime_error("duplicate tensor "+n);
   size_t total=0;for(auto const& x:s.tensors)total+=x.second.values.size();
   if(s.tensors.size()>=330||ggml_nelements(t)<=0||uint64_t(ggml_nelements(t))>s.cumulative_limit-total)throw std::runtime_error("cumulative capture limit");
   if(!t->buffer)throw std::runtime_error("missing tensor buffer");
   s.buffers.emplace(n,ggml_backend_buffer_name(t->buffer));
   s.tensors.emplace(n,s.read(t));return true;
  }catch(std::exception const& e){s.error=e.what();return false;}
  catch(...){s.error="unknown capture error";return false;}
 }
};
