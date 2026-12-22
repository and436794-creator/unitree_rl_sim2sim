#pragma once

#include <string>
#include <vector>

namespace unitree_sim2sim {

struct DeployConfig {
    std::string env_name;
    std::string robot_type = "go1";  // "go1", "h1", or "g1"
    std::string policy_onnx;
    std::string recovery_onnx;       // 可选：跌倒自恢复策略 ONNX（用于双策略 FSM 自动切换）
    std::string xml_path;

    double sim_dt = 0.004;
    double ctrl_dt = 0.02;
    int control_decimation = 5;
    double action_scale = 0.5;
    double kp = 35.0;
    double kd = 0.5;

    int num_obs = 48;
    int num_actions = 12;

    std::vector<double> default_angles;
    std::vector<double> init_qpos;
    double cmd_init[3] = {0.8, 0.0, 0.0};
    double cmd_limits[3] = {1.5, 0.8, 1.2};

    std::string root_body = "trunk";
    std::string imu_site = "imu";
};

bool loadDeployConfig(const std::string& yaml_path, DeployConfig& out);

} // namespace unitree_sim2sim
