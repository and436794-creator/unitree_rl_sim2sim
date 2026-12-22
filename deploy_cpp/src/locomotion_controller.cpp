#include "locomotion_controller.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>

namespace unitree_sim2sim {

bool LocomotionController::init(const mjModel* m, const DeployConfig& cfg) {
    cfg_ = cfg;
    if (!policy_.init(cfg_.policy_onnx, cfg_.num_obs, cfg_.num_actions)) {
        return false;
    }

    root_body_id_ = mj_name2id(m, mjOBJ_BODY, cfg_.root_body.c_str());
    imu_site_id_  = mj_name2id(m, mjOBJ_SITE, cfg_.imu_site.c_str());

    if (cfg_.robot_type == "g1") {
        local_linvel_sensor_ = mj_name2id(m, mjOBJ_SENSOR, "local_linvel_pelvis");
        gyro_sensor_         = mj_name2id(m, mjOBJ_SENSOR, "gyro_pelvis");
        upvector_sensor_     = mj_name2id(m, mjOBJ_SENSOR, "upvector_torso");
        gait_freq_           = 1.375;
    } else if (cfg_.robot_type == "h1") {
        local_linvel_sensor_ = mj_name2id(m, mjOBJ_SENSOR, "local_linvel");
        gyro_sensor_         = mj_name2id(m, mjOBJ_SENSOR, "gyro");
        upvector_sensor_     = mj_name2id(m, mjOBJ_SENSOR, "upvector");
        for (int i = 0; i < 3; ++i) {
            std::string ls = "left_foot" + std::to_string(i + 1) + "_floor_found";
            std::string rs = "right_foot" + std::to_string(i + 1) + "_floor_found";
            h1_left_foot_sensors_[i]  = mj_name2id(m, mjOBJ_SENSOR, ls.c_str());
            h1_right_foot_sensors_[i] = mj_name2id(m, mjOBJ_SENSOR, rs.c_str());
        }
        gait_freq_   = 1.25;
        foot_height_ = 0.16;
    } else {
        local_linvel_sensor_ = mj_name2id(m, mjOBJ_SENSOR, "local_linvel");
        gyro_sensor_         = mj_name2id(m, mjOBJ_SENSOR, "gyro");
        upvector_sensor_     = mj_name2id(m, mjOBJ_SENSOR, "upvector");
    }

    ctrl_lowers_.assign(static_cast<size_t>(cfg_.num_actions), -1e9);
    ctrl_uppers_.assign(static_cast<size_t>(cfg_.num_actions),  1e9);
    for (int i = 0; i < cfg_.num_actions && i < m->nu; ++i) {
        if (m->actuator_ctrllimited[i]) {
            ctrl_lowers_[static_cast<size_t>(i)] = m->actuator_ctrlrange[2 * i];
            ctrl_uppers_[static_cast<size_t>(i)] = m->actuator_ctrlrange[2 * i + 1];
        }
    }

    obs_buf_.assign(static_cast<size_t>(cfg_.num_obs), 0.0f);
    last_action_.assign(static_cast<size_t>(cfg_.num_actions), 0.0f);
    action_buf_.assign(static_cast<size_t>(cfg_.num_actions), 0.0f);
    rec_obs_buf_.assign(42, 0.0f);
    rec_last_action_.assign(static_cast<size_t>(cfg_.num_actions), 0.0f);
    rec_q_start_ = cfg_.default_angles;
    rec_q_fold_  = cfg_.default_angles;
    motor_targets_ = cfg_.default_angles;
    has_recovery_policy_ = false;
    mode_ = ControllerMode::LOCOMOTION;
    rec_stage_ = RecoveryStage::ROLLOVER_RL;
    fall_timer_ = 0.0;
    recover_ok_timer_ = 0.0;
    rec_stage_timer_ = 0.0;
    if (!cfg_.recovery_onnx.empty() && cfg_.robot_type == "go1") {
        std::ifstream ftest(cfg_.recovery_onnx);
        if (ftest.good()) {
            ftest.close();
            if (recovery_policy_.init(cfg_.recovery_onnx, 42, cfg_.num_actions)) {
                has_recovery_policy_ = true;
                std::cout << "[FSM] Loaded Fall-Recovery Policy: " << cfg_.recovery_onnx
                          << " (Auto LOCOMOTION <-> RECOVERY enabled)\n";
            }
        }
    }
    step_counter_ = 0;
    gait_phase_ = 0.0;
    reflex_timer_ = 0.0;
    reflex_active_ = false;
    last_infer_us_ = 0.0;

    std::cout << "[LocomotionController] Initialized for " << cfg_.env_name
              << " (" << cfg_.robot_type << ", nu=" << cfg_.num_actions
              << ", obs=" << cfg_.num_obs
              << ", sim_dt=" << cfg_.sim_dt << "s, decimation=" << cfg_.control_decimation << ")\n";
    return true;
}

void LocomotionController::applyModelOverrides(mjModel* m) const {
    m->opt.timestep = cfg_.sim_dt;
    // 与 mujoco_playground/go1/base.py 保持完全一致的 PD 参数同步
    if (cfg_.robot_type == "go1" && cfg_.kp > 0.0) {
        for (int i = 0; i < cfg_.num_actions && (6 + i) < m->nv; ++i) {
            m->dof_damping[6 + i] = cfg_.kd;
        }
        for (int i = 0; i < cfg_.num_actions && i < m->nu; ++i) {
            m->actuator_gainprm[i * mjNGAIN + 0] = cfg_.kp;
            m->actuator_biasprm[i * mjNBIAS + 1] = -cfg_.kp;
        }
    }
}

void LocomotionController::reset(mjModel* m, mjData* d) {
    mj_resetData(m, d);
    if (static_cast<int>(cfg_.init_qpos.size()) == m->nq) {
        for (int i = 0; i < m->nq; ++i) d->qpos[i] = cfg_.init_qpos[i];
    }
    for (int i = 0; i < cfg_.num_actions && i < m->nu; ++i) {
        d->ctrl[i] = cfg_.default_angles[static_cast<size_t>(i)];
        motor_targets_[static_cast<size_t>(i)] = cfg_.default_angles[static_cast<size_t>(i)];
    }
    std::fill(last_action_.begin(), last_action_.end(), 0.0f);
    std::fill(action_buf_.begin(), action_buf_.end(), 0.0f);
    std::fill(rec_last_action_.begin(), rec_last_action_.end(), 0.0f);
    step_counter_ = 0;
    gait_phase_ = 0.0;
    reflex_timer_ = 0.0;
    reflex_active_ = false;
    mode_ = ControllerMode::LOCOMOTION;
    rec_stage_ = RecoveryStage::ROLLOVER_RL;
    fall_timer_ = 0.0;
    recover_ok_timer_ = 0.0;
    rec_stage_timer_ = 0.0;
    mj_forward(m, d);
}

Eigen::Vector3d LocomotionController::readSensorVec3(const mjModel* m, const mjData* d, int sensor_id) const {
    if (sensor_id < 0) return Eigen::Vector3d::Zero();
    int adr = m->sensor_adr[sensor_id];
    return Eigen::Vector3d(d->sensordata[adr], d->sensordata[adr + 1], d->sensordata[adr + 2]);
}

void LocomotionController::buildObservation(
    const mjModel* m,
    const mjData* d,
    const Eigen::Vector3d& cmd_vel,
    RobotTelemetry& telem
) {
    // 1. 机身局部线速度与角速度
    Eigen::Vector3d linvel = readSensorVec3(m, d, local_linvel_sensor_);
    Eigen::Vector3d gyro   = readSensorVec3(m, d, gyro_sensor_);

    // 2. 重力投影（IMU 坐标系下的世界 -Z 方向: R_imu^T * [0, 0, -1]）
    Eigen::Vector3d gravity(0.0, 0.0, -1.0);
    if (imu_site_id_ >= 0) {
        const double* R = d->site_xmat + 9 * imu_site_id_; // row-major 3x3
        // R^T * [0, 0, -1] = -(row 2 of R)
        gravity = Eigen::Vector3d(-R[6], -R[7], -R[8]);
    }

    // 若传感器未定义则从 freejoint 四元数与速度回退计算
    if (local_linvel_sensor_ < 0 && imu_site_id_ >= 0) {
        const double* R = d->site_xmat + 9 * imu_site_id_;
        Eigen::Matrix3d Rm;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Rm(r, c) = R[3 * r + c];
        linvel = Rm.transpose() * Eigen::Vector3d(d->qvel[0], d->qvel[1], d->qvel[2]);
    }
    if (gyro_sensor_ < 0) {
        gyro = Eigen::Vector3d(d->qvel[3], d->qvel[4], d->qvel[5]);
    }

    telem.cmd_vel = cmd_vel;
    telem.base_lin_vel = linvel;
    telem.base_ang_vel = gyro;
    telem.projected_gravity = gravity;
    telem.base_height = d->qpos[2];

    // 跌倒判定：与训练环境一致（upvector_z 过低或机身高度过低）
    Eigen::Vector3d upvec = (upvector_sensor_ >= 0) ? readSensorVec3(m, d, upvector_sensor_) : (-gravity);
    const double min_h = (cfg_.robot_type == "h1") ? 0.50 : ((cfg_.robot_type == "g1") ? 0.35 : 0.14);
    telem.fallen = (upvec.z() < 0.25) || (d->qpos[2] < min_h);

    int idx = 0;
    auto push3 = [&](const Eigen::Vector3d& v) {
        obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(v.x());
        obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(v.y());
        obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(v.z());
    };

    if (cfg_.robot_type == "h1") {
        // Unitree H1 观测顺序 (113维):
        // [gyro(3), upvector(3), q-q0(19), qd(19), last_act(19), cmd(3),
        //  qvel_hist(19), qpos_err_hist(19), contact(2), cos/sin phase(4), gait_freq(1), gait(1), foot_height(1)]
        push3(gyro);
        push3(upvec);
        for (int i = 0; i < cfg_.num_actions; ++i) {
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(d->qpos[7 + i] - cfg_.default_angles[static_cast<size_t>(i)]);
        }
        for (int i = 0; i < cfg_.num_actions; ++i) {
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(d->qvel[6 + i]);
        }
        for (int i = 0; i < cfg_.num_actions; ++i) {
            obs_buf_[static_cast<size_t>(idx++)] = last_action_[static_cast<size_t>(i)];
        }
        push3(cmd_vel);
        for (int i = 0; i < cfg_.num_actions; ++i) {
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(d->qvel[6 + i]);
        }
        for (int i = 0; i < cfg_.num_actions; ++i) {
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(d->qpos[7 + i] - motor_targets_[static_cast<size_t>(i)]);
        }
        float left_contact = 0.0f, right_contact = 0.0f;
        for (int i = 0; i < 3; ++i) {
            if (h1_left_foot_sensors_[i] >= 0 && d->sensordata[m->sensor_adr[h1_left_foot_sensors_[i]]] > 0.0) {
                left_contact = 1.0f;
            }
            if (h1_right_foot_sensors_[i] >= 0 && d->sensordata[m->sensor_adr[h1_right_foot_sensors_[i]]] > 0.0) {
                right_contact = 1.0f;
            }
        }
        obs_buf_[static_cast<size_t>(idx++)] = left_contact;
        obs_buf_[static_cast<size_t>(idx++)] = right_contact;
        double p0 = gait_phase_;
        double p1 = gait_phase_ + 3.14159265358979323846;
        obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(std::cos(p0));
        obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(std::cos(p1));
        obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(std::sin(p0));
        obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(std::sin(p1));
        obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(gait_freq_);
        obs_buf_[static_cast<size_t>(idx++)] = 0.0f; // gait = 0 (walk)
        obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(foot_height_);
    } else if (cfg_.robot_type == "g1") {
        // G1 观测顺序: [linvel(3), gyro(3), gravity(3), cmd(3), q-q0(29), qd(29), last_act(29), cos/sin phase(4)]
        push3(linvel);
        push3(gyro);
        push3(gravity);
        push3(cmd_vel);
        for (int i = 0; i < cfg_.num_actions; ++i) {
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(d->qpos[7 + i] - cfg_.default_angles[static_cast<size_t>(i)]);
        }
        for (int i = 0; i < cfg_.num_actions; ++i) {
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(d->qvel[6 + i]);
        }
        for (int i = 0; i < cfg_.num_actions; ++i) {
            obs_buf_[static_cast<size_t>(idx++)] = last_action_[static_cast<size_t>(i)];
        }
        double p0 = gait_phase_;
        double p1 = gait_phase_ + 3.14159265358979323846;
        if (idx + 4 <= cfg_.num_obs) {
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(std::cos(p0));
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(std::cos(p1));
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(std::sin(p0));
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(std::sin(p1));
        }
    } else {
        // Go1 观测顺序 (48维或50维相位小跑): [linvel(3), gyro(3), gravity(3), q-q0(12), qd(12), last_act(12), cmd(3), optional cos/sin(phi)(2)]
        // 外力扰动反射（Push-Recovery Reflex Stepping，模仿实机 Capture-Point 保护机制）：
        // 当站立状态下检测到机身受冲击（横向/纵向速度 > 0.12 m/s 或倾角 > 4° 或角速度 > 0.6 rad/s），
        // 立刻唤醒 2.5 Hz 对角小跑步态时钟并注入顺应性速度阻尼，主动跨步卸力后再平稳恢复四足站立
        Eigen::Vector3d eff_cmd = cmd_vel;
        bool moving = (cmd_vel.norm() > 0.05);
        if (cfg_.num_obs >= 50) {
            const bool disturbed = (linvel.head<2>().norm() > 0.12) ||
                                   (gravity.head<2>().norm() > 0.07) ||
                                   (gyro.head<2>().norm() > 0.60);
            if (!moving && disturbed) {
                reflex_timer_ = 0.80;
            } else {
                reflex_timer_ = std::max(0.0, reflex_timer_ - cfg_.ctrl_dt);
            }
            reflex_active_ = (!moving && reflex_timer_ > 0.0);
            if (reflex_active_) {
                moving = true;
                eff_cmd.x() = std::clamp(0.35 * linvel.x(), -0.4, 0.4);
                eff_cmd.y() = std::clamp(0.35 * linvel.y(), -0.4, 0.4);
                eff_cmd.z() = 0.0;
            }
        } else {
            reflex_active_ = false;
        }

        push3(linvel);
        push3(gyro);
        push3(gravity);
        for (int i = 0; i < cfg_.num_actions; ++i) {
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(d->qpos[7 + i] - cfg_.default_angles[static_cast<size_t>(i)]);
        }
        for (int i = 0; i < cfg_.num_actions; ++i) {
            obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(d->qvel[6 + i]);
        }
        for (int i = 0; i < cfg_.num_actions; ++i) {
            obs_buf_[static_cast<size_t>(idx++)] = last_action_[static_cast<size_t>(i)];
        }
        push3(eff_cmd);
        if (idx + 2 <= cfg_.num_obs) {
            obs_buf_[static_cast<size_t>(idx++)] = moving ? static_cast<float>(std::cos(gait_phase_)) : 1.0f;
            obs_buf_[static_cast<size_t>(idx++)] = moving ? static_cast<float>(std::sin(gait_phase_)) : 0.0f;
        }
    }
}

void LocomotionController::buildRecoveryObservation(
    const mjModel* m,
    const mjData* d,
    RobotTelemetry& telem
) {
    // Go1Getup 精确 42 维观测: [gyro(3), gravity(3), q-q0(12), qd(12), rec_last_act(12)]
    Eigen::Vector3d linvel = readSensorVec3(m, d, local_linvel_sensor_);
    Eigen::Vector3d gyro   = readSensorVec3(m, d, gyro_sensor_);
    Eigen::Vector3d gravity(0.0, 0.0, -1.0);
    if (imu_site_id_ >= 0) {
        const double* R = d->site_xmat + 9 * imu_site_id_;
        gravity = Eigen::Vector3d(-R[6], -R[7], -R[8]);
    }
    telem.base_lin_vel = linvel;
    telem.base_ang_vel = gyro;
    telem.projected_gravity = gravity;
    telem.base_height = d->qpos[2];

    int idx = 0;
    auto push3 = [&](const Eigen::Vector3d& v) {
        rec_obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(v.x());
        rec_obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(v.y());
        rec_obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(v.z());
    };
    push3(gyro);
    push3(gravity);
    for (int i = 0; i < cfg_.num_actions; ++i) {
        rec_obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(d->qpos[7 + i] - cfg_.default_angles[static_cast<size_t>(i)]);
    }
    for (int i = 0; i < cfg_.num_actions; ++i) {
        rec_obs_buf_[static_cast<size_t>(idx++)] = static_cast<float>(d->qvel[6 + i]);
    }
    for (int i = 0; i < cfg_.num_actions; ++i) {
        rec_obs_buf_[static_cast<size_t>(idx++)] = rec_last_action_[static_cast<size_t>(i)];
    }
}

void LocomotionController::step(
    const mjModel* m,
    mjData* d,
    const Eigen::Vector3d& cmd_vel,
    RobotTelemetry& telem
) {
    if (step_counter_ % cfg_.control_decimation == 0) {
        // 多策略分层有限状态机（Hierarchical FSM）：
        // LOCOMOTION_RL -> (跌倒检测) -> ROLLOVER_RL -> FOLD_KNEES -> ALIGN_LEGS -> STANDUP_PD -> LOCOMOTION_RL
        Eigen::Vector3d upvec = (upvector_sensor_ >= 0) ? readSensorVec3(m, d, upvector_sensor_) : Eigen::Vector3d(0, 0, 1);
        Eigen::Vector3d gyro_now = readSensorVec3(m, d, gyro_sensor_);
        if (has_recovery_policy_ && mode_ == ControllerMode::LOCOMOTION) {
            const bool is_down = (upvec.z() < 0.35) || (d->qpos[2] < 0.15);
            if (is_down) {
                fall_timer_ += cfg_.ctrl_dt;
                if (fall_timer_ >= 0.25) {
                    mode_ = ControllerMode::RECOVERY;
                    rec_stage_ = RecoveryStage::ROLLOVER_RL;
                    std::fill(rec_last_action_.begin(), rec_last_action_.end(), 0.0f);
                    recover_ok_timer_ = 0.0;
                    rec_stage_timer_ = 0.0;
                    std::cout << "[FSM] Fall detected (up_z=" << upvec.z() << ", z=" << d->qpos[2]
                              << "m) -> Switching LOCOMOTION -> RECOVERY (Stage 1: ROLLOVER_RL)\n";
                }
            } else {
                fall_timer_ = 0.0;
            }
        }

        if (mode_ == ControllerMode::RECOVERY && has_recovery_policy_) {
            static constexpr double kPreRecQ[12] = {
                -0.35, 1.18, -2.78,  0.36, 1.18, -2.78,
                -0.38, 1.17, -2.78,  0.39, 1.16, -2.78
            };
            auto quinticS = [](double t, double dur) {
                double u = std::clamp(t / dur, 0.0, 1.0);
                return u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
            };
            buildRecoveryObservation(m, d, telem);
            telem.cmd_vel = cmd_vel;
            telem.fallen = false;

            if (rec_stage_ == RecoveryStage::ROLLOVER_RL) {
                last_infer_us_ = recovery_policy_.infer(rec_obs_buf_, action_buf_);
                for (int i = 0; i < cfg_.num_actions; ++i) {
                    float a = std::clamp(action_buf_[static_cast<size_t>(i)], -1.0f, 1.0f);
                    rec_last_action_[static_cast<size_t>(i)] = a;
                    double target = d->qpos[7 + i] + static_cast<double>(a) * 0.5;
                    motor_targets_[static_cast<size_t>(i)] = std::clamp(
                        target,
                        ctrl_lowers_[static_cast<size_t>(i)],
                        ctrl_uppers_[static_cast<size_t>(i)]
                    );
                }
                if (upvec.z() > 0.85 && gyro_now.norm() < 1.8) {
                    recover_ok_timer_ += cfg_.ctrl_dt;
                    if (recover_ok_timer_ >= 0.35) {
                        rec_stage_ = RecoveryStage::FOLD_KNEES;
                        rec_stage_timer_ = 0.0;
                        for (int i = 0; i < cfg_.num_actions; ++i) {
                            rec_q_start_[static_cast<size_t>(i)] = d->qpos[7 + i];
                            rec_q_fold_[static_cast<size_t>(i)]  = d->qpos[7 + i];
                        }
                        for (int leg = 0; leg < 4; ++leg) rec_q_fold_[static_cast<size_t>(3 * leg + 2)] = -2.78;
                        std::cout << "[FSM] Upright flipped -> Stage 2: FOLD_KNEES\n";
                    }
                } else {
                    recover_ok_timer_ = 0.0;
                }
            } else if (rec_stage_ == RecoveryStage::FOLD_KNEES) {
                rec_stage_timer_ += cfg_.ctrl_dt;
                double s = quinticS(rec_stage_timer_, 0.35);
                for (int i = 0; i < cfg_.num_actions; ++i) {
                    motor_targets_[static_cast<size_t>(i)] =
                        (1.0 - s) * rec_q_start_[static_cast<size_t>(i)] + s * rec_q_fold_[static_cast<size_t>(i)];
                }
                if (rec_stage_timer_ >= 0.40) {
                    rec_stage_ = RecoveryStage::ALIGN_LEGS;
                    rec_stage_timer_ = 0.0;
                    for (int i = 0; i < cfg_.num_actions; ++i) rec_q_start_[static_cast<size_t>(i)] = d->qpos[7 + i];
                    std::cout << "[FSM] Knees tucked -> Stage 3: ALIGN_LEGS\n";
                }
            } else if (rec_stage_ == RecoveryStage::ALIGN_LEGS) {
                rec_stage_timer_ += cfg_.ctrl_dt;
                double s = quinticS(rec_stage_timer_, 0.50);
                for (int i = 0; i < cfg_.num_actions; ++i) {
                    motor_targets_[static_cast<size_t>(i)] =
                        (1.0 - s) * rec_q_start_[static_cast<size_t>(i)] + s * kPreRecQ[i];
                }
                if (rec_stage_timer_ >= 0.55) {
                    rec_stage_ = RecoveryStage::STANDUP_PD;
                    rec_stage_timer_ = 0.0;
                    for (int i = 0; i < cfg_.num_actions; ++i) rec_q_start_[static_cast<size_t>(i)] = d->qpos[7 + i];
                    std::cout << "[FSM] Feet planted -> Stage 4: STANDUP_PD\n";
                }
            } else { // STANDUP_PD
                rec_stage_timer_ += cfg_.ctrl_dt;
                double s = quinticS(rec_stage_timer_, 0.70);
                for (int i = 0; i < cfg_.num_actions; ++i) {
                    motor_targets_[static_cast<size_t>(i)] =
                        (1.0 - s) * rec_q_start_[static_cast<size_t>(i)] + s * cfg_.default_angles[static_cast<size_t>(i)];
                }
                if (rec_stage_timer_ >= 0.80) {
                    if (upvec.z() < 0.75) {
                        rec_stage_ = RecoveryStage::ROLLOVER_RL;
                        recover_ok_timer_ = 0.0;
                        std::fill(rec_last_action_.begin(), rec_last_action_.end(), 0.0f);
                    } else {
                        mode_ = ControllerMode::LOCOMOTION;
                        std::fill(last_action_.begin(), last_action_.end(), 0.0f);
                        gait_phase_ = 0.0;
                        fall_timer_ = 0.0;
                        reflex_timer_ = 0.0;
                        reflex_active_ = false;
                        std::cout << "[FSM] Fully recovered (z=" << d->qpos[2]
                                  << "m, up_z=" << upvec.z() << ") -> Resuming LOCOMOTION!\n";
                    }
                }
            }
        } else {
            buildObservation(m, d, cmd_vel, telem);

            // 形态学 Z2 矢状面对称（仅对旧版 48 维无时钟策略启用；50 维相位小跑策略已原生左右对称且保持时钟连续）
            const bool use_go1_mirror = (cfg_.robot_type == "go1" && cfg_.num_obs == 48 &&
                                         cfg_.num_actions == 12 && cmd_vel.y() < -0.02);
            auto mirrorGo1Joint12 = [](float* v) {
                constexpr int kPerm[12] = {3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8};
                constexpr float kSign[12] = {-1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, 1.f};
                float tmp[12];
                for (int i = 0; i < 12; ++i) tmp[i] = v[kPerm[i]] * kSign[i];
                for (int i = 0; i < 12; ++i) v[i] = tmp[i];
            };
            if (use_go1_mirror) {
                obs_buf_[1]  = -obs_buf_[1];  // linvel vy
                obs_buf_[3]  = -obs_buf_[3];  // gyro wx
                obs_buf_[5]  = -obs_buf_[5];  // gyro wz
                obs_buf_[7]  = -obs_buf_[7];  // gravity gy
                mirrorGo1Joint12(obs_buf_.data() + 9);   // q - q0
                mirrorGo1Joint12(obs_buf_.data() + 21);  // dq
                mirrorGo1Joint12(obs_buf_.data() + 33);  // last_action
                obs_buf_[46] = -obs_buf_[46]; // cmd vy
                obs_buf_[47] = -obs_buf_[47]; // cmd wz
            }

            last_infer_us_ = policy_.infer(obs_buf_, action_buf_);
            if (use_go1_mirror) {
                mirrorGo1Joint12(action_buf_.data());
            }

            for (int i = 0; i < cfg_.num_actions; ++i) {
                float a = std::clamp(action_buf_[static_cast<size_t>(i)], -1.0f, 1.0f);
                last_action_[static_cast<size_t>(i)] = a;
                if (cfg_.robot_type == "h1") {
                    double next_target = d->ctrl[i] + static_cast<double>(a) * cfg_.action_scale;
                    motor_targets_[static_cast<size_t>(i)] = std::clamp(
                        next_target,
                        ctrl_lowers_[static_cast<size_t>(i)],
                        ctrl_uppers_[static_cast<size_t>(i)]
                    );
                } else {
                    motor_targets_[static_cast<size_t>(i)] =
                        cfg_.default_angles[static_cast<size_t>(i)] + static_cast<double>(a) * cfg_.action_scale;
                }
            }
            if (cfg_.robot_type == "go1") {
                if (cmd_vel.norm() > 0.05 || reflex_active_) {
                    gait_phase_ = std::fmod(gait_phase_ + 2.0 * 3.14159265358979323846 * 2.5 * cfg_.ctrl_dt,
                                            2.0 * 3.14159265358979323846);
                } else {
                    gait_phase_ = 0.0;
                }
            } else {
                gait_phase_ = std::fmod(gait_phase_ + 2.0 * 3.14159265358979323846 * gait_freq_ * cfg_.ctrl_dt,
                                        2.0 * 3.14159265358979323846);
            }
        }
    } else {
        telem.cmd_vel = cmd_vel;
        telem.base_lin_vel = readSensorVec3(m, d, local_linvel_sensor_);
        telem.base_ang_vel = readSensorVec3(m, d, gyro_sensor_);
        telem.base_height = d->qpos[2];
    }

    double max_tau = 0.0;
    for (int i = 0; i < cfg_.num_actions && i < m->nu; ++i) {
        d->ctrl[i] = motor_targets_[static_cast<size_t>(i)];
        max_tau = std::max(max_tau, std::fabs(d->actuator_force[i]));
    }
    telem.infer_us = last_infer_us_;
    telem.max_ctrl_torque = max_tau;
    telem.mode = mode_;
    ++step_counter_;
}

} // namespace unitree_sim2sim
