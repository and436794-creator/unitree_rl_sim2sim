#include "onnx_policy.hpp"
#include <chrono>
#include <iostream>

namespace unitree_sim2sim {

bool OnnxPolicyRunner::init(const std::string& onnx_path, int expected_obs_dim, int expected_act_dim) {
    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        session_ = std::make_unique<Ort::Session>(env_, onnx_path.c_str(), opts);

        Ort::AllocatorWithDefaultOptions alloc;
        auto in_name = session_->GetInputNameAllocated(0, alloc);
        auto out_name = session_->GetOutputNameAllocated(0, alloc);
        input_name_str_ = in_name.get();
        output_name_str_ = out_name.get();
        input_names_[0] = input_name_str_.c_str();
        output_names_[0] = output_name_str_.c_str();

        obs_dim_ = expected_obs_dim;
        act_dim_ = expected_act_dim;
        input_shape_[0] = 1;
        input_shape_[1] = obs_dim_;
        output_shape_[0] = 1;
        output_shape_[1] = act_dim_;

        // Warm-up run so first control tick has zero JIT/allocator jitter
        std::vector<float> dummy_obs(static_cast<size_t>(obs_dim_), 0.0f);
        std::vector<float> dummy_act(static_cast<size_t>(act_dim_), 0.0f);
        infer(dummy_obs, dummy_act);

        std::cout << "[OnnxPolicyRunner] Loaded " << onnx_path
                  << " | input=" << input_name_str_ << "[1," << obs_dim_ << "]"
                  << " -> output=" << output_name_str_ << "[1," << act_dim_ << "]\n";
        return true;
    } catch (const Ort::Exception& e) {
        std::cerr << "[OnnxPolicyRunner] ONNX Runtime error: " << e.what() << std::endl;
        return false;
    }
}

double OnnxPolicyRunner::infer(const std::vector<float>& obs, std::vector<float>& action_out) {
    auto t0 = std::chrono::steady_clock::now();

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info_,
        const_cast<float*>(obs.data()),
        static_cast<size_t>(obs_dim_),
        input_shape_,
        2
    );
    Ort::Value output_tensor = Ort::Value::CreateTensor<float>(
        mem_info_,
        action_out.data(),
        static_cast<size_t>(act_dim_),
        output_shape_,
        2
    );

    session_->Run(
        Ort::RunOptions{nullptr},
        input_names_, &input_tensor, 1,
        output_names_, &output_tensor, 1
    );

    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

} // namespace unitree_sim2sim
