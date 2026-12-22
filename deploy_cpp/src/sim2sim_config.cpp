#include "sim2sim_config.hpp"
#include <yaml-cpp/yaml.h>
#include <iostream>

namespace unitree_sim2sim {

bool loadDeployConfig(const std::string& yaml_path, DeployConfig& out) {
    try {
        YAML::Node cfg = YAML::LoadFile(yaml_path);
        if (cfg["env_name"])           out.env_name           = cfg["env_name"].as<std::string>();
        if (cfg["robot_type"])         out.robot_type         = cfg["robot_type"].as<std::string>();
        if (cfg["policy_onnx"])        out.policy_onnx        = cfg["policy_onnx"].as<std::string>();
        if (cfg["recovery_onnx"])      out.recovery_onnx      = cfg["recovery_onnx"].as<std::string>();
        if (cfg["xml_path"])           out.xml_path           = cfg["xml_path"].as<std::string>();
        if (cfg["sim_dt"])             out.sim_dt             = cfg["sim_dt"].as<double>();
        if (cfg["ctrl_dt"])            out.ctrl_dt            = cfg["ctrl_dt"].as<double>();
        if (cfg["control_decimation"]) out.control_decimation = cfg["control_decimation"].as<int>();
        if (cfg["action_scale"])       out.action_scale       = cfg["action_scale"].as<double>();
        if (cfg["kp"])                 out.kp                 = cfg["kp"].as<double>();
        if (cfg["kd"])                 out.kd                 = cfg["kd"].as<double>();
        if (cfg["num_obs"])            out.num_obs            = cfg["num_obs"].as<int>();
        if (cfg["num_actions"])        out.num_actions        = cfg["num_actions"].as<int>();
        if (cfg["default_angles"])     out.default_angles     = cfg["default_angles"].as<std::vector<double>>();
        if (cfg["init_qpos"])          out.init_qpos          = cfg["init_qpos"].as<std::vector<double>>();
        if (cfg["cmd_init"] && cfg["cmd_init"].size() == 3) {
            for (int i = 0; i < 3; ++i) out.cmd_init[i] = cfg["cmd_init"][i].as<double>();
        }
        if (cfg["cmd_limits"] && cfg["cmd_limits"].size() == 3) {
            for (int i = 0; i < 3; ++i) out.cmd_limits[i] = cfg["cmd_limits"][i].as<double>();
        }
        if (cfg["root_body"]) out.root_body = cfg["root_body"].as<std::string>();
        if (cfg["imu_site"])  out.imu_site  = cfg["imu_site"].as<std::string>();
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[DeployConfig] Failed to load " << yaml_path << ": " << e.what() << std::endl;
        return false;
    }
}

} // namespace unitree_sim2sim
