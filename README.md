# Unitree Quadruped & Humanoid RL Locomotion Training + C++ MuJoCo Sim2Sim Framework

An end-to-end GPU reinforcement learning locomotion pipeline (**JAX + MuJoCo MJX + Brax PPO**) paired with a **unified, zero-allocation C++17 + ONNX Runtime + MuJoCo 4.2 + ROS2 Foxy Sim2Sim deployment and perturbation benchmarking framework**, supporting **both quadruped (`Unitree Go1`, 12-DOF) and full-size bipedal humanoid (`Unitree H1`, 19-DOF)** robots without modifying core C++ deployment code.

---

## Key Highlights

- **Multi-Morphology GPU PPO Training on Consumer Hardware** (`training/train_locomotion.py`):
  - Runs **2,048 parallel MuJoCo MJX environments** on a consumer **RTX 3060 Laptop (6 GB VRAM)** at `77k–115k` env steps/s (`~1.3 GB` VRAM).
  - **Unitree Go1 (Quadruped, 12-DOF)**: Phase-clocked Asymmetric Actor-Critic PPO (`PhaseTrotGo1Env`, 2.5 Hz gait clock, 50-dim actor `[512, 256, 128]` SiLU MLP + 125-dim privileged critic), domain randomization, push-hardened random lateral velocity kicks (`[0.3, 2.2] m/s`), achieving **94.9% pure diagonal trot (`FR↔RL = +1.00`, `FL↔RR = +0.99`, `0.0%` pacing)** in 140M steps (21 min).
  - **Unitree H1 (Full-Size Humanoid, 19-DOF)**: Proprioceptive gait-conditioned PPO (113-dim observation with 6-channel foot-floor contact sensors, gait phase clock, incremental delta-position control, 100M steps in 21.6 min).
- **Bit-Exact Standalone ONNX Export & Realistic Sim2Sim Physics**:
  - Compiles Flax/Brax weights + observation running normalization `(obs - mean) / std` + `tanh` head into a standalone ONNX graph, numerically verified against JAX deterministic inference (**`7.15e-07`** on Go1, **`6.22e-05`** on H1).
  - Automatically packages standalone MuJoCo XML + meshes + YAML deploy configs (`configs/<tag>.yaml`) with full-body anti-clipping floor collisions, realistic friction, 15-iteration contact solver, and crisp tiled lab lighting/shadows.
- **Unified C++17 ONNX Runtime + MuJoCo 4.2 + ROS2 Foxy Engine** (`deploy_cpp/`):
  - YAML-driven multi-morphology runtime (50 Hz ONNX inference + 250 Hz physics & PD loop): switches between **Go1 (48 obs / 12 act)**, **H1 (113 obs / 19 act)**, and **G1 (103 obs / 29 act)** via `--config`.
  - **Zero-Shot Complex Terrain Course (`configs/go1_complex.yaml`)**: Blind proprioceptive traversal across 5 realistic obstacles (continuous speed bumps, 10° up/down ramps + 0.21 m platform, `μ = 0.22` low-friction ice patch, uneven debris blocks, 3-step staircase) — **5/5 cleared with 0 falls** (and survives 15 s `+75 N / -90 N` push benchmark on-course with `vx RMSE = 0.134 m/s`).
  - **4-Phase Hierarchical Multi-Policy Fall-Recovery FSM (`LOCOMOTION_RL ↔ ROLLOVER_RL → FOLD_KNEES → ALIGN_LEGS → STANDUP_PD`)**: Automatically detects falls (`up_z < 0.35`), hot-swaps to `models/go1_getup.onnx` (42-dim RL self-righting, `max |ORT - JAX| = 7.75e-07`), performs collision-free quintic leg tuck + stand-up, and seamlessly resumes diagonal trot (**5/5 = 100% recovery** from 180° upside-down/side/diagonal flips).
  - **IMU-Triggered Push-Recovery Reflex Stepping**: Automatically wakes up the 2.5 Hz trot clock when disturbed while standing, surviving **`±150 N` lateral pushes (`tilt ≤ 9.6°`)** both standing and walking.
  - Real-time CPU ONNX inference latency: **`21.4 µs` avg (Go1)** / **`14.7 µs` avg (H1)** (< 0.15% of 50 Hz budget).
  - Interactive 3D GLFW viewer (60 Hz direct-polled `WASD/QE`/Arrows teleop + `Space` `±65 N` / `K` `±120 N` / `F` `240 N + 45 Nm` knockdown flip with 3D red force arrow & live FSM HUD) + optional **ROS2 Foxy** `/cmd_vel` (`geometry_msgs/msg/Twist`) subscriber (`-DENABLE_ROS2=ON`).

---

## Quantitative Benchmark Results (Unified C++17 Sim2Sim Engine)

### Dual-Morphology Comparison (15 s Multi-Command + `+75 N` @ 5 s / `-90 N` @ 10 s Dual Impulse)

| Metric | Unitree Go1 (Quadruped, 12-DOF) | Unitree H1 (Humanoid, 19-DOF) |
|---|---|---|
| **Training Steps / Time (RTX 3060 6 GB)** | **140M steps / 21.1 min** (`110,747 sps`) | **100M steps / 21.6 min** (`77,123 sps`) |
| **Observation / Action Dim** | `50 -> 12` (2.5 Hz Phase-Clocked Trot) | `113 -> 19` (Incremental Delta Target) |
| **Gait Quality (Diagonal Correlation)** | **`94.9%` Diagonal Trot (`FR↔RL=+1.00`, `0.0%` Pace)** | **Periodic Bipedal Gait (`z ∈ [0.95, 1.01] m`)** |
| **15 s Dual-Push Survival (`+75 N` & `-90 N`)** | **100% Survived (`t = 15.000 s`)** | **100% Survived (`t = 15.000 s`)** |
| **Symmetric Lateral Push Recovery (0.18 s)** | **100% Survived `±150 N` walking (`tilt ≤ 10.3°`)** | **Survives `±90 N` walking** |
| **Velocity Tracking RMSE (`vx / vy / wz`)** | **`0.115 m/s` / `0.137 m/s` / `0.070 rad/s`** | **`0.303 m/s` / `0.232 m/s` / `0.569 rad/s`** |
| **C++ ONNX Runtime Latency (CPU)** | **`22.1 µs` avg / `45.8 µs` max** | **`14.7 µs` avg / `40.2 µs` max** |

### Unitree Go1 Quadruped Benchmark
![Go1 Training & C++ Sim2Sim Benchmark](docs/images/go1_sim2sim_benchmark.png)

### Unitree H1 Full-Size Bipedal Humanoid Benchmark
![H1 Training & C++ Sim2Sim Benchmark](docs/images/h1_sim2sim_benchmark.png)

---

## Project Structure

```text
unitree_rl_sim2sim/
├── training/
│   └── train_locomotion.py          # GPU PPO trainer (Go1 / H1 / G1) + exact ONNX & YAML exporter
├── deploy_cpp/
│   ├── include/
│   │   ├── sim2sim_config.hpp       # YAML deploy configuration loader
│   │   ├── onnx_policy.hpp          # Low-jitter ONNX Runtime C++ wrapper
│   │   └── locomotion_controller.hpp# Unified multi-morphology (Go1/H1/G1) 50Hz RL + 250Hz PD loop
│   └── src/                         # C++17 implementations + Z2 mirror equivariance + GLFW/ROS2 bridge
├── configs/
│   ├── go1_flat.yaml                # Unitree Go1 deployment config
│   └── h1_flat.yaml                 # Unitree H1 humanoid deployment config
├── models/
│   ├── go1_flat.onnx                # Verified Go1 locomotion policy (180M push-hardened)
│   └── h1_flat.onnx                 # Verified H1 humanoid locomotion policy (100M)
├── scripts/plot_sim2sim.py          # Automated training & Sim2Sim benchmark plotting
├── docs/                            # Exported CSV logs & benchmark figures
└── third_party/                     # ONNX Runtime C++ 1.19.2, mujoco_playground, unitree_rl_gym
```

---

## Build & Run

### 1. Train & Export ONNX Policy (Conda `unitree_rl`)
```bash
conda activate unitree_rl
# Unitree Go1 Quadruped (180M push-hardened)
python training/train_locomotion.py --env Go1JoystickFlatTerrain --tag go1_flat --timesteps 180000000 --num-envs 2048
# Unitree H1 Full-Size Humanoid (100M)
python training/train_locomotion.py --env H1JoystickGaitTracking --tag h1_flat --timesteps 100000000 --num-envs 2048
```

### 2. Build C++17 Sim2Sim Deploy Engine (Standalone or ROS2 Foxy)
```bash
# Standalone C++17 + ONNX Runtime + MuJoCo 4.2
cmake -B build && cmake --build build -j4

# With ROS2 Foxy /cmd_vel teleop
source /opt/ros/foxy/setup.bash
cmake -B build_ros2 -DENABLE_ROS2=ON && cmake --build build_ros2 -j4
```

### 3. Run Interactive 3D Sim2Sim & Push-Recovery Benchmarks
```bash
# Interactive 3D GUI — Unitree Go1 Complex Terrain Course + Auto Fall-Recovery FSM!
# (Hold WASD/QE, 1/2=Cruise, Space=+-65N, K=+-120N, F=Knockdown Flip -> Auto Self-Right, R=Reset)
./build/sim2sim_deploy --config configs/go1_complex.yaml

# Interactive 3D GUI — Unitree Go1 Flat Terrain (with Auto Fall-Recovery FSM)
./build/sim2sim_deploy --config configs/go1_flat.yaml

# Interactive 3D GUI — Unitree H1 Full-Size Humanoid (exact same C++ binary!)
./build/sim2sim_deploy --config configs/h1_flat.yaml

# Headless 15s velocity-tracking + dual impulse (+75N / -90N) benchmarks
./build/sim2sim_deploy --config configs/go1_flat.yaml --benchmark --csv docs/data/sim2sim_go1_flat.csv
./build/sim2sim_deploy --config configs/h1_flat.yaml --benchmark --csv docs/data/sim2sim_h1_flat.csv
```
