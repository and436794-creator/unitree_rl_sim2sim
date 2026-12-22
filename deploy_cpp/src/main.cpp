#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#ifdef USE_ROS2
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <thread>
#endif

#include "sim2sim_config.hpp"
#include "locomotion_controller.hpp"

using namespace unitree_sim2sim;

namespace {

mjModel* g_m = nullptr;
mjData* g_d = nullptr;
mjvCamera g_cam;
mjvOption g_opt;
mjvScene g_scn;
mjrContext g_con;

bool g_btn_left = false, g_btn_mid = false, g_btn_right = false;
double g_lastx = 0.0, g_lasty = 0.0;

Eigen::Vector3d g_cmd(0.0, 0.0, 0.0);
DeployConfig g_cfg;
bool g_request_reset = false;
bool g_cruise_mode = false; // false = 游戏式按住即走松手即停（极灵敏）；true = 巡航定速模式
double g_push_timer = 0.0;
double g_push_force_y = 0.0;
double g_push_torque_x = 0.0;

void mouse_button(GLFWwindow* window, int, int, int) {
    g_btn_left  = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT)   == GLFW_PRESS);
    g_btn_mid   = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS);
    g_btn_right = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT)  == GLFW_PRESS);
    glfwGetCursorPos(window, &g_lastx, &g_lasty);
}

void mouse_move(GLFWwindow* window, double xpos, double ypos) {
    if (!g_btn_left && !g_btn_mid && !g_btn_right) return;
    double dx = xpos - g_lastx, dy = ypos - g_lasty;
    g_lastx = xpos; g_lasty = ypos;
    int w = 0, h = 0;
    glfwGetWindowSize(window, &w, &h);
    if (h <= 0) return;
    bool shift = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                  glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);
    mjtMouse act = g_btn_right ? (shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V)
                 : (g_btn_left ? (shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V) : mjMOUSE_ZOOM);
    mjv_moveCamera(g_m, act, dx / h, dy / h, &g_cam);
}

void scroll(GLFWwindow*, double, double yoffset) {
    mjv_moveCamera(g_m, mjMOUSE_ZOOM, 0, -0.05 * yoffset, &g_cam);
}

void keyboard(GLFWwindow* window, int key, int, int act, int) {
    if (act != GLFW_PRESS) return;
    if (key == GLFW_KEY_C) {
        g_cruise_mode = !g_cruise_mode;
        if (!g_cruise_mode) g_cmd.setZero();
        std::cout << "[Teleop] Mode = " << (g_cruise_mode ? "CRUISE (Sticky Speed)" : "DIRECT (Hold WASD/QE)") << "\n";
    } else if (key == GLFW_KEY_1) {
        g_cruise_mode = true;
        g_cmd = Eigen::Vector3d(0.8, 0.0, 0.0);
    } else if (key == GLFW_KEY_2) {
        g_cruise_mode = true;
        g_cmd = Eigen::Vector3d(1.2, 0.0, 0.0);
    } else if (key == GLFW_KEY_X) {
        g_cruise_mode = false;
        g_cmd.setZero();
    } else if (key == GLFW_KEY_SPACE) {
        g_push_timer = 0.18;
        g_push_force_y = (g_push_force_y >= 0.0) ? -65.0 : 65.0;
        g_push_torque_x = 0.0;
        std::cout << "[Perturbation] Applied lateral impulse Fy = " << g_push_force_y << " N for 0.18 s\n";
    } else if (key == GLFW_KEY_K) {
        g_push_timer = 0.18;
        g_push_force_y = (g_push_force_y >= 0.0) ? -120.0 : 120.0;
        g_push_torque_x = 0.0;
        std::cout << "[Perturbation] Applied HEAVY lateral impulse Fy = " << g_push_force_y << " N for 0.18 s\n";
    } else if (key == GLFW_KEY_F) {
        g_push_timer = 0.24;
        g_push_force_y = -240.0;
        g_push_torque_x = 45.0;
        std::cout << "[Perturbation] Applied KNOCKDOWN FLIP impulse (Fy=-240 N, Tx=+45 Nm) -> Watch Auto Fall-Recovery FSM!\n";
    } else if (key == GLFW_KEY_R) {
        g_request_reset = true;
    } else if (key == GLFW_KEY_ESCAPE) {
        glfwSetWindowShouldClose(window, GLFW_TRUE);
    }
}

// 60 Hz 连续轮询键盘状态（消除系统按键重复延迟，实现跟手、即时的游戏式操控）
void pollDirectTeleop(GLFWwindow* window, double dt_frame) {
    double target_vx = 0.0, target_vy = 0.0, target_wz = 0.0;
    bool any_key = false;
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)    { target_vx += std::min(1.0, g_cfg.cmd_limits[0]); any_key = true; }
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)  { target_vx -= std::min(0.8, g_cfg.cmd_limits[0]); any_key = true; }
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)                                                      { target_vy += std::min(0.6, g_cfg.cmd_limits[1]); any_key = true; }
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)                                                      { target_vy -= std::min(0.6, g_cfg.cmd_limits[1]); any_key = true; }
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS)  { target_wz += std::min(1.0, g_cfg.cmd_limits[2]); any_key = true; }
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) { target_wz -= std::min(1.0, g_cfg.cmd_limits[2]); any_key = true; }

    if (any_key) {
        g_cruise_mode = false;
    }
    if (!g_cruise_mode) {
        // 一阶快速平滑（约 0.12s 达到目标速度，既灵敏又不突变抽搐）
        double alpha = std::min(1.0, dt_frame * 10.0);
        g_cmd.x() += alpha * (target_vx - g_cmd.x());
        g_cmd.y() += alpha * (target_vy - g_cmd.y());
        g_cmd.z() += alpha * (target_wz - g_cmd.z());
        if (!any_key && g_cmd.norm() < 0.02) g_cmd.setZero();
    }
}

// 自动化 Sim2Sim 性能与抗推力基准测试（无头高速运行 + CSV 导出）
void runSim2SimBenchmark(mjModel* m, const DeployConfig& cfg, const std::string& csv_path) {
    mjData* d = mj_makeData(m);
    LocomotionController ctrl;
    if (!ctrl.init(m, cfg)) {
        mj_deleteData(d);
        return;
    }
    ctrl.reset(m, d);

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "time,cmd_vx,cmd_vy,cmd_wz,vx,vy,wz,height,push_fy,infer_us,max_tau\n";
    }

    double sum_sq_vx = 0.0, sum_sq_vy = 0.0, sum_sq_wz = 0.0;
    double sum_infer_us = 0.0, max_infer_us = 0.0, max_tau = 0.0;
    int eval_steps = 0, infer_count = 0, total_steps = 0;
    bool survived = true;
    double survive_time = 0.0;

    // 15 秒多工况测试：变速跟踪 + 两次侧向冲击推力（t=5s: +75 N, t=10s: -90 N）
    const double duration = 15.0;
    while (d->time < duration) {
        double t = d->time;
        Eigen::Vector3d cmd(0.8, 0.0, 0.0);
        if (t < 4.0)       cmd = Eigen::Vector3d(0.8, 0.0, 0.0);
        else if (t < 8.0)  cmd = Eigen::Vector3d(1.0, 0.0, 0.4);
        else if (t < 12.0) cmd = Eigen::Vector3d(0.6, 0.3, -0.3);
        else               cmd = Eigen::Vector3d(0.0, 0.0, 0.0);

        double fy = 0.0;
        if (t >= 5.0 && t <= 5.20)       fy =  75.0;
        else if (t >= 10.0 && t <= 10.20) fy = -90.0;

        if (ctrl.rootBodyId() >= 0) {
            d->xfrc_applied[6 * ctrl.rootBodyId() + 1] = fy;
        }

        RobotTelemetry telem;
        ctrl.step(m, d, cmd, telem);
        mj_step(m, d);
        ++total_steps;

        if (total_steps % cfg.control_decimation == 1) {
            sum_infer_us += telem.infer_us;
            max_infer_us = std::max(max_infer_us, telem.infer_us);
            ++infer_count;
        }
        max_tau = std::max(max_tau, telem.max_ctrl_torque);

        if (t >= 1.0) {
            sum_sq_vx += std::pow(telem.base_lin_vel.x() - cmd.x(), 2);
            sum_sq_vy += std::pow(telem.base_lin_vel.y() - cmd.y(), 2);
            sum_sq_wz += std::pow(telem.base_ang_vel.z() - cmd.z(), 2);
            ++eval_steps;
        }

        if (csv.is_open() && (total_steps % 5 == 0)) {
            csv << std::fixed << std::setprecision(5)
                << t << "," << cmd.x() << "," << cmd.y() << "," << cmd.z() << ","
                << telem.base_lin_vel.x() << "," << telem.base_lin_vel.y() << "," << telem.base_ang_vel.z() << ","
                << telem.base_height << "," << fy << "," << telem.infer_us << "," << telem.max_ctrl_torque << "\n";
        }

        if (telem.fallen) {
            survived = false;
            survive_time = t;
            break;
        }
        survive_time = t;
    }

    double rmse_vx = std::sqrt(sum_sq_vx / std::max(1, eval_steps));
    double rmse_vy = std::sqrt(sum_sq_vy / std::max(1, eval_steps));
    double rmse_wz = std::sqrt(sum_sq_wz / std::max(1, eval_steps));
    double avg_us  = sum_infer_us / std::max(1, infer_count);

    std::cout << "\n================ C++ ONNX/MuJoCo Sim2Sim Benchmark ================\n"
              << std::fixed << std::setprecision(3)
              << "  Environment      : " << cfg.env_name << "\n"
              << "  Survived 15s Push: " << (survived ? "YES (75N & -90N impulse)" : "NO")
              << " (t=" << survive_time << "s)\n"
              << "  RMSE vx / vy / wz: " << rmse_vx << " m/s | " << rmse_vy << " m/s | " << rmse_wz << " rad/s\n"
              << "  ONNX Infer Time  : avg=" << std::setprecision(1) << avg_us
              << " us | max=" << max_infer_us << " us (50 Hz budget = 20000 us)\n"
              << "  Peak Joint Torque: " << std::setprecision(2) << max_tau << " Nm\n"
              << "===================================================================\n";

    mj_deleteData(d);
}

} // namespace

int main(int argc, char** argv) {
    std::string config_path = "configs/go1_flat.yaml";
    std::string csv_path;
    bool benchmark = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            config_path = argv[++i];
        } else if (std::strcmp(argv[i], "--benchmark") == 0) {
            benchmark = true;
        } else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
            csv_path = argv[++i];
        }
    }

    if (!loadDeployConfig(config_path, g_cfg)) {
        return 1;
    }
    g_cmd = Eigen::Vector3d(g_cfg.cmd_init[0], g_cfg.cmd_init[1], g_cfg.cmd_init[2]);

    char err[1024] = {0};
    g_m = mj_loadXML(g_cfg.xml_path.c_str(), nullptr, err, sizeof(err));
    if (!g_m) {
        std::cerr << "[MuJoCo] Load XML failed (" << g_cfg.xml_path << "): " << err << std::endl;
        return 1;
    }

    LocomotionController ctrl;
    if (!ctrl.init(g_m, g_cfg)) {
        mj_deleteModel(g_m);
        return 1;
    }
    ctrl.applyModelOverrides(g_m);

    if (benchmark) {
        runSim2SimBenchmark(g_m, g_cfg, csv_path);
        mj_deleteModel(g_m);
        return 0;
    }

    g_d = mj_makeData(g_m);
    ctrl.reset(g_m, g_d);

#ifdef USE_ROS2
    rclcpp::init(argc, argv);
    auto ros_node = std::make_shared<rclcpp::Node>("unitree_sim2sim_node");
    auto sub = ros_node->create_subscription<geometry_msgs::msg::Twist>(
        "/cmd_vel", 10,
        [](const geometry_msgs::msg::Twist::SharedPtr msg) {
            g_cmd.x() = std::clamp(msg->linear.x,  -g_cfg.cmd_limits[0], g_cfg.cmd_limits[0]);
            g_cmd.y() = std::clamp(msg->linear.y,  -g_cfg.cmd_limits[1], g_cfg.cmd_limits[1]);
            g_cmd.z() = std::clamp(msg->angular.z, -g_cfg.cmd_limits[2], g_cfg.cmd_limits[2]);
        });
    std::atomic<bool> ros_running{true};
    std::thread ros_thread([&]() {
        rclcpp::executors::SingleThreadedExecutor exec;
        exec.add_node(ros_node);
        while (ros_running.load() && rclcpp::ok()) {
            exec.spin_some(std::chrono::milliseconds(5));
        }
    });
    std::cout << "[ROS2] Subscribed to /cmd_vel (geometry_msgs/Twist)\n";
#endif

    if (!glfwInit()) return 1;
    std::string title = "Unitree C++ ONNX/MuJoCo Sim2Sim - " + g_cfg.env_name;
    GLFWwindow* window = glfwCreateWindow(1280, 860, title.c_str(), nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    mjv_defaultCamera(&g_cam);
    mjv_defaultOption(&g_opt);
    mjv_defaultScene(&g_scn);
    mjr_defaultContext(&g_con);

    mjv_makeScene(g_m, &g_scn, 4000);
    mjr_makeContext(g_m, &g_con, mjFONTSCALE_150);

    g_cam.type = mjCAMERA_TRACKING;
    g_cam.trackbodyid = std::max(1, ctrl.rootBodyId());
    g_cam.azimuth = 135;
    g_cam.elevation = -18;
    g_cam.distance = (g_cfg.robot_type == "h1") ? 3.2 : ((g_cfg.robot_type == "g1") ? 2.6 : 2.0);

    glfwSetMouseButtonCallback(window, mouse_button);
    glfwSetCursorPosCallback(window, mouse_move);
    glfwSetScrollCallback(window, scroll);
    glfwSetKeyCallback(window, keyboard);

    std::cout << "Controls:\n"
              << "  Hold [W/S/A/D/Q/E] or Arrows: Instant Responsive Teleop (release to stop)\n"
              << "  [1] Cruise 0.8 m/s  [2] Cruise 1.2 m/s  [X] Stop\n"
              << "  [Space] +-65N Push  [K] +-120N Heavy Push  [F] Knockdown Flip (FSM Self-Right)  [R] Reset\n";

    RobotTelemetry last_telem;
    while (!glfwWindowShouldClose(window)) {
        pollDirectTeleop(window, 1.0 / 60.0);

        if (g_request_reset) {
            g_request_reset = false;
            g_push_timer = 0.0;
            ctrl.reset(g_m, g_d);
        }

        mjtNum simstart = g_d->time;
        while (g_d->time - simstart < 1.0 / 60.0) {
            if (g_push_timer > 0.0) {
                if (ctrl.rootBodyId() >= 0) {
                    g_d->xfrc_applied[6 * ctrl.rootBodyId() + 1] = g_push_force_y;
                    g_d->xfrc_applied[6 * ctrl.rootBodyId() + 3] = g_push_torque_x;
                }
                g_push_timer -= g_m->opt.timestep;
            } else if (ctrl.rootBodyId() >= 0) {
                g_d->xfrc_applied[6 * ctrl.rootBodyId() + 1] = 0.0;
                g_d->xfrc_applied[6 * ctrl.rootBodyId() + 3] = 0.0;
            }

            ctrl.step(g_m, g_d, g_cmd, last_telem);
            mj_step(g_m, g_d);
        }

        mjrRect viewport = {0, 0, 0, 0};
        glfwGetFramebufferSize(window, &viewport.width, &viewport.height);
        mjv_updateScene(g_m, g_d, &g_opt, nullptr, &g_cam, mjCAT_ALL, &g_scn);
        // 施加侧向推力时在机身位置绘制醒目的 3D 红色外力箭头，直观展示抗踹物理过程
        if (g_push_timer > 0.0 && ctrl.rootBodyId() >= 0 && g_scn.ngeom < g_scn.maxgeom) {
            const float red[4] = {1.0f, 0.15f, 0.1f, 0.95f};
            mjvGeom* arrow = g_scn.geoms + g_scn.ngeom;
            mjv_initGeom(arrow, mjGEOM_ARROW, nullptr, nullptr, nullptr, red);
            const double* bpos = g_d->xpos + 3 * ctrl.rootBodyId();
            double dir = (g_push_force_y >= 0.0) ? 1.0 : -1.0;
            mjtNum from[3] = {bpos[0], bpos[1] - dir * 0.45, bpos[2] + 0.05};
            mjtNum to[3]   = {bpos[0], bpos[1] - dir * 0.08, bpos[2] + 0.05};
            mjv_connector(arrow, mjGEOM_ARROW, 0.018, from, to);
            arrow->category = mjCAT_DECOR;
            g_scn.ngeom++;
        }
        mjr_render(viewport, &g_scn, &g_con);

        std::ostringstream hud;
        hud << std::fixed << std::setprecision(2)
            << "Env: " << g_cfg.env_name << " | 50Hz ONNX + " << static_cast<int>(1.0 / g_cfg.sim_dt) << "Hz MuJoCo"
            << " | FSM: " << (last_telem.mode == ControllerMode::RECOVERY ? "RECOVERY (SELF-RIGHTING!)" : "LOCOMOTION") << "\n"
            << "Teleop [" << (g_cruise_mode ? "CRUISE 1/2" : "HOLD WASD/QE") << "]: vx=" << g_cmd.x() << " vy=" << g_cmd.y() << " wz=" << g_cmd.z() << "\n"
            << "Act: vx=" << last_telem.base_lin_vel.x()
            << " vy=" << last_telem.base_lin_vel.y()
            << " wz=" << last_telem.base_ang_vel.z()
            << " | z=" << last_telem.base_height << "m\n"
            << "ONNX Infer: " << std::setprecision(1) << last_telem.infer_us << " us"
            << " | [Space]=65N [K]=120N [F]=Flip" << (g_push_timer > 0.0 ? " [PUSHING!]" : "")
            << " | [R]=Reset";
        mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, hud.str().c_str(), nullptr, &g_con);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

#ifdef USE_ROS2
    ros_running.store(false);
    if (ros_thread.joinable()) ros_thread.join();
    rclcpp::shutdown();
#endif

    mjv_freeScene(&g_scn);
    mjr_freeContext(&g_con);
    mj_deleteData(g_d);
    mj_deleteModel(g_m);
    glfwTerminate();
    return 0;
}
