// Research single-sequence native graph input. Explicitly fail closed on
// unsupported batching/sequence layouts. Separate process per context.
// No external target retrieval; fit-only immutable support and weight assets.
#pragma once
#include "native_hash.hpp"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <vector>
class r38_engram_input : public llm_graph_input_i {
    struct asset {
        std::vector<ggml_fp16_t> table;
        std::vector<float> w;
        std::map<int,std::string> alias;
        std::set<std::vector<std::string>> supported;
        std::vector<int> history;
        explicit asset(const char *dir) {
            if(!dir || !*dir)throw std::runtime_error("Engram assets required");
            std::string root(dir);
            auto exact=[&](const std::string &n,void *ptr,size_t bytes) {
                std::ifstream f(root+"/"+n,std::ios::binary);
                if(!f.read((char*)ptr,bytes)||f.peek()!=EOF)throw std::runtime_error("Engram asset size "+n);
            };
            table.resize(81920*32);w.resize(542721);
            exact("table.f16",table.data(),table.size()*2);
            exact("projection.f32",w.data(),w.size()*4);
            for(float a:w)if(!std::isfinite(a))throw std::runtime_error("nonfinite weight");
            for(auto a:table)if(!std::isfinite(ggml_fp16_to_fp32(a)))throw std::runtime_error("nonfinite table");
            auto unhex=[](std::string s) {
                if(s.empty()||s.size()%2)throw std::runtime_error("bad key");
                std::string x;for(size_t i=0;i<s.size();i+=2)x+=char(std::stoul(s.substr(i,2),nullptr,16));return x;
            };
            std::ifstream f(root+"/support.txt");unsigned n,na;int id;std::string k;
            if(!(f>>na)||na>120832)throw std::runtime_error("aliases");
            for(unsigned i=0;i<na;i++){if(!(f>>id>>k)||id<0||id>=120832||!alias.emplace(id,unhex(k)).second)throw std::runtime_error("alias");}
            unsigned count;if(!(f>>count)||count>10000)throw std::runtime_error("support count");
            std::set<std::array<unsigned,3>> sigs;
            for(unsigned i=0;i<count;i++){
                if(!(f>>n)||(n!=2&&n!=3))throw std::runtime_error("order");
                std::vector<std::string> a;
                for(unsigned j=0;j<n;j++){if(!(f>>k))throw std::runtime_error("key");a.push_back(unhex(k));}
                if(!supported.insert(a).second||!sigs.insert({n,r38_engram::index(a,n,0),r38_engram::index(a,n,1)}).second)throw std::runtime_error("ambiguous key");
            }
            if(f>>k)throw std::runtime_error("trailing support");
            std::cerr<<"R38_ENGRAM_ASSET "<<count<<" "<<na<<std::endl;
        }
        std::string canonical(int id)const{auto p=alias.find(id);return p==alias.end()?"T:"+std::to_string(id):p->second;}
    };
    static asset & state(){static thread_local asset a(std::getenv("MT_R38_ENGRAM_ASSETS"));return a;}
    ggml_tensor *z,*wk,*wv,*wq,*g;
    int nt;
    float b;
    static ggml_tensor * normalize(ggml_context *c,ggml_tensor*x){
        auto *n=ggml_clamp(c,ggml_sqrt(c,ggml_sum_rows(c,ggml_sqr(c,x))),1e-6f,1e30f);
        return ggml_div(c,x,ggml_repeat(c,n,x));
    }
public:
    r38_engram_input(ggml_context*c,int n):nt(n) {
        auto&a=state();b=a.w.back();
        z=ggml_new_tensor_2d(c,GGML_TYPE_F32,128,n);
        wk=ggml_new_tensor_2d(c,GGML_TYPE_F32,128,128);
        wv=ggml_new_tensor_2d(c,GGML_TYPE_F32,128,2048);
        wq=ggml_new_tensor_2d(c,GGML_TYPE_F32,2048,128);
        g=ggml_new_tensor_2d(c,GGML_TYPE_F32,2048,1);
        for(auto*t:{z,wk,wv,wq,g})ggml_set_input(t);
    }
    void set_input(const llama_ubatch *u) override {
        if(!u||!u->token||!u->pos||u->n_tokens!=(unsigned)nt||u->n_pos!=1||u->n_seqs_unq!=1||u->is_mixed())throw std::runtime_error("Engram single sequence only");
        auto&a=state();std::vector<float> buf(nt*128,0.0f);
        unsigned accepted=0;
        for(int i=0;i<nt;i++){
            int p=u->pos[i],id=u->token[i];
            if(u->n_seq_id[i]!=1||u->seq_id[i][0]!=0||p<0||p>=(int)2048||id<0||id>=120832||p>(int)a.history.size())throw std::runtime_error("Engram causal history gap");
            // At position zero or rewind, discard stale suffix; only the actual
            // consumed prefix is retained. No future token read.
            a.history.resize(p);a.history.push_back(id);
            int observed[4]={-1,-1,-1,-1};
            for(unsigned n:{2u,3u}){
                if(a.history.size()<n)continue;
                std::vector<std::string> key;
                for(size_t j=a.history.size()-n;j<a.history.size();j++)key.push_back(a.canonical(a.history[j]));
                if(!a.supported.count(key))continue;
                for(unsigned h=0;h<2;h++){
                    auto ix=r38_engram::index(key,n,h);observed[(n-2)*2+h]=ix;
                    ggml_fp16_to_fp32_row(a.table.data()+ix*32,buf.data()+128*i+32*((n-2)*2+h),32);
                }
                ++accepted;
            }
            std::cerr<<"R38_BRIDGE_INDEX "<<p;
            for(int x:observed)std::cerr<<" "<<x;
            std::cerr<<std::endl;
            const char * path=std::getenv("MT_R38_BRIDGE_GATHER");
            if(!path||!*path)throw std::runtime_error("bridge gather path");
            std::ofstream trace(path,std::ios::binary|std::ios::app);
            trace.write((const char*)(buf.data()+128*i),128*sizeof(float));
            if(!trace)throw std::runtime_error("bridge gather write");
        }
        ggml_backend_tensor_set(z,buf.data(),0,buf.size()*4);
        ggml_backend_tensor_set(wk,a.w.data(),0,16384*4);
        ggml_backend_tensor_set(wv,a.w.data()+16384,0,262144*4);
        ggml_backend_tensor_set(wq,a.w.data()+278528,0,262144*4);
        ggml_backend_tensor_set(g,a.w.data()+540672,0,2048*4);
        std::cerr<<"R38_ENGRAM_LOOKUP "<<u->pos[0]<<" "<<nt<<" "<<accepted<<std::endl;
    }
    bool can_reuse(const llm_graph_params &) override{return true;}
    ggml_tensor* apply(ggml_context*c,ggml_tensor*h){
        auto*hn=ggml_rms_norm(c,h,1e-5f);
        auto*q=normalize(c,ggml_mul_mat(c,wq,hn));
        auto*k=normalize(c,ggml_mul_mat(c,wk,z));
        auto*conf=ggml_sigmoid(c,ggml_scale(c,ggml_sum_rows(c,ggml_mul(c,q,k)),4.0f));
        auto*v=ggml_mul_mat(c,wv,z);
        auto*gate=ggml_scale(c,ggml_tanh(c,ggml_scale_bias(c,ggml_mul_mat(c,g,hn),1.0f,b)),.5f);
        auto*delta=ggml_mul(c,v,ggml_repeat(c,ggml_mul(c,gate,conf),v));
        ggml_set_name(delta,"r38_engram_delta");
        return ggml_add(c,h,delta);
    }
};
