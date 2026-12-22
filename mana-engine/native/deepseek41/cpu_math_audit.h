#pragma once
// Diagnostic only. Construct an independent public GGML CPU graph from the
// currently leased encoded expert weights. Never enable in performance runs.
#include "ggml-cpu.h"
#include <memory>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <algorithm>

template<class Job> double mana_engine_cpu_graph_audit(const Job& j, bool openai=false, const float* gate_bias=nullptr, const float* up_bias=nullptr, const int* expert_ids=nullptr){
 double maximum_relative=0;
 for(int e=0;e<j.count;++e){
  ggml_init_params init{2u<<20,nullptr,true};
  std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init(init),ggml_free);
  if(!ctx)throw std::runtime_error("CPU math audit context allocation failed");
  auto*c=ctx.get();ggml_tensor*w[3];
  for(int p=0;p<3;++p){w[p]=ggml_new_tensor_2d(c,j.weights[p]->type,j.weights[p]->ne[0],j.weights[p]->ne[1]);
   if(w[p]->nb[1]!=j.weights[p]->nb[1])throw std::runtime_error("audit requires contiguous expert rows");
   w[p]->data=const_cast<char*>(j.data[e][p]);}
  auto*x=ggml_new_tensor_2d(c,GGML_TYPE_F32,j.hidden,1);
  x->data=j.box.input+(j.box.positions[e]/MANA_ENGINE41_ROUTED_EXPERTS)*j.hidden;
  auto*g=ggml_mul_mat(c,w[0],x);auto*u=ggml_mul_mat(c,w[1],x);
  if(gate_bias!=nullptr){auto*b=ggml_new_tensor_2d(c,GGML_TYPE_F32,j.ff,1);b->data=const_cast<float*>(gate_bias+size_t(expert_ids[e])*j.ff);g=ggml_add(c,g,b);}
  if(up_bias!=nullptr){auto*b=ggml_new_tensor_2d(c,GGML_TYPE_F32,j.ff,1);b->data=const_cast<float*>(up_bias+size_t(expert_ids[e])*j.ff);u=ggml_add(c,u,b);}
  auto*a=openai?ggml_swiglu_oai(c,g,u,1.702f,7.0f):j.clamp>0?ggml_swiglu_clamp(c,g,u,j.clamp):ggml_swiglu_split(c,g,u);
  auto*y=ggml_mul_mat(c,w[2],a);auto*graph=ggml_new_graph_custom(c,64,false);ggml_build_forward_expand(graph,y);
  std::vector<std::vector<float>> storage;
  for(int n=0;n<ggml_graph_n_nodes(graph);++n){auto*t=ggml_graph_node(graph,n);if(!t->data){storage.emplace_back((ggml_nbytes(t)+3)/4);t->data=storage.back().data();}}
  auto plan=ggml_graph_plan(graph,1,nullptr);std::vector<uint8_t> work(plan.work_size);plan.work_data=work.data();
  if(ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS)throw std::runtime_error("CPU reference graph failed");
  const auto*reference=static_cast<float*>(y->data);double error=0,norm=0,peak_error=0,peak=0;
  for(int i=0;i<j.hidden;++i){double r=reference[i],v=j.box.output[e*j.hidden+i];
   if(!std::isfinite(r)||!std::isfinite(v))throw std::runtime_error("nonfinite CPU expert reference");
   error+=(r-v)*(r-v);norm+=r*r;peak_error=std::max(peak_error,std::abs(r-v));peak=std::max(peak,std::abs(r));}
  double relative=std::sqrt(error/std::max(norm,1e-30));maximum_relative=std::max(relative,maximum_relative);
  if(relative>2e-5 && peak_error>1e-5*(1+peak))throw std::runtime_error("CPU expert differs from independent GGML graph: relative L2="+std::to_string(relative));
 }
 return maximum_relative;
}
