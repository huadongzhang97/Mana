#pragma once
#include "ggml-backend.h"
#include <cstddef>
#include <string>
#include <vector>
#include <stdexcept>
namespace mana_engine_joint {
std::string placement();
struct capacity_error : std::runtime_error {using std::runtime_error::runtime_error;};
void begin_request(size_t activation_budget);
void select_group(int first,int end,int layers);
void select_chunk(size_t position);
void finish_request();
bool active();
bool final_group();
bool layer_in_group(int layer);
ggml_status compute(ggml_backend_sched_t sched,ggml_cgraph*gf);
std::string statistics();
}
namespace mana_engine41 {
std::string joint_plan(int layers,const std::string&mode,int group_limit);
void joint_enter(int first,int end);
void joint_leave();
std::string joint_statistics();
std::string joint_seed(size_t bytes,int layers);
}
