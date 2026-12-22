#pragma once

#include "sim2sim_config.hpp"
#include "onnx_policy.hpp"
#include <Eigen/Dense>
#include <mujoco/mujoco.h>
#include <vector>

namespace unitree_sim2sim {

enum class ControllerMode {
    LOCOMOTION = 0,
    RECOVERY = 1
};

enum class RecoveryStage {
    ROLLOVER_RL = 0,
    FOLD_KNEES  = 1,
    ALIGN_LEGS  = 2,
    STANDUP_PD  = 3
};

struct RobotTelemetry {
    Eigen::Vector3d cmd_vel = Eigen::Vector3d::Zero();
    Eigen::Vector3d base_lin_vel = Eigen::Vector3d::Zero(); // 机身局部坐标系线速度
    Eigen::Vector3d base_ang_vel = Eigen::Vector3d::Zero(); // 机身局部坐标系角速度
    Eigen::Vector3d projected_gravity = Eigen::Vector3d(0.0, 0.0, -1.0);
    double base_height = 0.0;
    double infer_us = 0.0;
    double max_ctrl_torque = 0.0;
    bool fallen = false;
    ControllerMode mode = ControllerMode::LOCOMOTION;
};

// 通用多形态腿足/人形 RL 实时部署控制器（50 Hz 策略推理 + 250/500 Hz 物理控制）
// 兼容 Unitree Go1 四足（48 维观测 / 12 维动作）与 Unitree G1 人形（103 维观测 / 29 维动作）
class LocomotionController {
public:
    bool init(const mjModel* m, const DeployConfig& cfg);
    void reset(mjModel* m, mjData* d);

    // 在每个物理步调用；内部按 control_decimation 触发 ONNX 推理并更新执行器目标
    void step(const mjModel* m, mjData* d, const Eigen::Vector3d& cmd_vel, RobotTelemetry& telem);

    // 将配置中的 PD 增益与时间步精确同步到 mjModel（保证与训练环境 100% 一致）
    void applyModelOverrides(mjModel* m) const;

    int rootBodyId() const { return root_body_id_; }
    ControllerMode mode() const { return mode_; }
    bool hasRecoveryPolicy() const { return has_recovery_policy_; }

private:
    void buildObservation(const mjModel* m, const mjData* d, const Eigen::Vector3d& cmd_vel, RobotTelemetry& telem);
    void buildRecoveryObservation(const mjModel* m, const mjData* d, RobotTelemetry& telem);
    Eigen::Vector3d readSensorVec3(const mjModel* m, const mjData* d, int sensor_id) const;

    DeployConfig cfg_;
    OnnxPolicyRunner policy_;
    OnnxPolicyRunner recovery_policy_;
    bool has_recovery_policy_ = false;
    ControllerMode mode_ = ControllerMode::LOCOMOTION;
    RecoveryStage rec_stage_ = RecoveryStage::ROLLOVER_RL;
    double fall_timer_ = 0.0;
    double recover_ok_timer_ = 0.0;
    double rec_stage_timer_ = 0.0;
    std::vector<double> rec_q_start_;
    std::vector<double> rec_q_fold_;

    int root_body_id_ = -1;
    int imu_site_id_ = -1;
    int local_linvel_sensor_ = -1;
    int gyro_sensor_ = -1;
    int upvector_sensor_ = -1;
    int h1_left_foot_sensors_[3] = {-1, -1, -1};
    int h1_right_foot_sensors_[3] = {-1, -1, -1};

    int step_counter_ = 0;
    double gait_phase_ = 0.0;
    double gait_freq_ = 1.35;
    double foot_height_ = 0.16;
    double reflex_timer_ = 0.0;
    bool reflex_active_ = false;
    double last_infer_us_ = 0.0;

    std::vector<float> obs_buf_;
    std::vector<float> last_action_;
    std::vector<float> action_buf_;
    std::vector<float> rec_obs_buf_;
    std::vector<float> rec_last_action_;
    std::vector<double> motor_targets_;
    std::vector<double> ctrl_lowers_;
    std::vector<double> ctrl_uppers_;
};

} // namespace unitree_sim2sim
