#pragma once

#include <memory>
#include <string>
#include <vector>
#include <onnxruntime_cxx_api.h>

namespace unitree_sim2sim {

// 实时 ONNX Runtime C++ 策略推理封装（单线程低抖动、零推理期动态内存分配）
class OnnxPolicyRunner {
public:
    OnnxPolicyRunner() = default;

    bool init(const std::string& onnx_path, int expected_obs_dim, int expected_act_dim);

    // 执行单步策略推理 obs -> action，返回推理耗时（微秒 us）
    double infer(const std::vector<float>& obs, std::vector<float>& action_out);

    int obsDim() const { return obs_dim_; }
    int actDim() const { return act_dim_; }

private:
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "unitree_rl_sim2sim"};
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo mem_info_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};

    std::string input_name_str_;
    std::string output_name_str_;
    const char* input_names_[1] = {nullptr};
    const char* output_names_[1] = {nullptr};

    int obs_dim_ = 0;
    int act_dim_ = 0;
    int64_t input_shape_[2] = {1, 0};
    int64_t output_shape_[2] = {1, 0};
};

} // namespace unitree_sim2sim
