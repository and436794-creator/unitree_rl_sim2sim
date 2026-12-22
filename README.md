# Unitree Quadruped & Humanoid RL Locomotion Training + C++17 MuJoCo/ROS2 Sim2Sim Framework

An end-to-end GPU reinforcement learning locomotion pipeline (**JAX + MuJoCo MJX + Brax PPO**) paired with a **unified, zero-allocation C++17 + ONNX Runtime + MuJoCo 4.2 + ROS2 Foxy Sim2Sim deployment framework**, supporting **both quadruped (`Unitree Go1`, 12-DOF) and full-size bipedal humanoid (`Unitree H1`, 19-DOF)** robots with a single C++ executable.

---

## Live Sim2Sim Showcase

> **3-in-1 Highlights**: *(1) Unitree Go1 Zero-Shot 5-Zone Complex Terrain Blind Traversal (2.5 Hz Diagonal Trot)* · *(2) Standing `-120 N` IMU Push Reflex + Knockdown Flip → 4-Phase Hierarchical Auto Fall-Recovery FSM* · *(3) Unitree H1 19-DOF Full-Size Bipedal Humanoid Walking + `-90 N` Impulse Rejection*

![Unitree Go1 & H1 C++17 Sim2Sim Live Demo](docs/media/unitree_sim2sim_demo.gif)

**[Download / Watch Full 960×540 @ 30 FPS HD Video (`docs/media/unitree_sim2sim_demo.mp4`)](docs/media/unitree_sim2sim_demo.mp4)**

![3-Scene Showcase Grid](docs/images/demo_showcase_grid.png)

---

## System Architecture

```text
GPU Parallel RL Training (JAX + MuJoCo MJX + Brax, 2048 envs on RTX 3060 6GB)
 ├── PhaseTrotGo1Env  (50-dim obs, 2.5 Hz trot clock, Asymmetric AC PPO, 110k sps)
 ├── FastGo1GetupEnv  (42-dim obs, 8-sphere proxy rollover, 64k sps in 8 min)
 └── H1JoystickGait   (113-dim obs, 19-DOF humanoid, 6 foot contacts, 77k sps)
          │
          ▼  Bit-Exact ONNX Graph Export (baked-in obs norm + SiLU + tanh, diff < 1e-5)
          │
Unified C++17 Real-Time Sim2Sim Engine (50 Hz ONNX ~15-22 us + 250 Hz MuJoCo 4.2 PD)
 ├── YAML Multi-Morphology Loader (Go1 Quadruped / H1 Humanoid / G1 Humanoid)
 ├── IMU Push-Recovery Reflex Stepping (±150 N standing & walking survival)
 ├── 4-Phase Hierarchical Fall-Recovery FSM (ROLLOVER_RL → FOLD → ALIGN → STAND → TROT)
 └── Interactive 3D GLFW Teleop (WASD/QE, 3D Force Arrow) + ROS2 Foxy /cmd_vel Bridge
```

---

## Key Engineering Highlights

- **Phase-Clocked Diagonal Trot (`PhaseTrotGo1Env`)**:
  - Resolves unconstrained PPO pacing/pronking local optima by injecting a **2.5 Hz gait clock `[cos(φ), sin(φ)]`** (`48 → 50 dim`) and purely positive phase-synchronized contact/height rewards.
  - Achieves **`94.9%` pure diagonal 2-foot stance (`FR↔RL = +1.00`, `FL↔RR = +0.99`, `0.0%` pacing)**, flat `0.305 m` torso height, and **`0.115 m/s`** forward velocity RMSE.
- **IMU-Triggered Push-Recovery Reflex Stepping**:
  - Monitors proprioceptive velocity/tilt/gyro while standing (`cmd = 0`); automatically wakes up the 2.5 Hz trot clock with compliant damping (`0.35 * v_xy`) under external impulses, lifting standing lateral push survival from `-65 N` (static tipping limit) to **`±150 N` (`max tilt ≤ 9.6°`)**.
- **4-Phase Hierarchical Multi-Policy Fall-Recovery FSM**:
  - `LOCOMOTION_RL` (`go1_flat.onnx`) → fall detected (`up_z < 0.35`) → **`Stage 1: ROLLOVER_RL`** (`go1_getup.onnx`, `max |ORT - JAX| = 7.75e-07`) → **`Stage 2: FOLD_KNEES`** (quintic knee tuck) → **`Stage 3: ALIGN_LEGS`** → **`Stage 4: STANDUP_PD`** → seamless hot-swap back to diagonal trot.
  - **`5/5 (100%)`** end-to-end self-righting & trot resumption across 180° roll/pitch, ±90° side, and 135° diagonal flips on full-collision MuJoCo 4.2.
- **Zero-Shot Complex Terrain Blind Traversal (`configs/go1_complex.yaml`)**:
  - Proprioception-only traversal across **5 realistic obstacles**: continuous speed bumps, 10° up/down ramps + 0.21 m platform, `μ = 0.22` low-friction ice patch, random uneven debris blocks, and a 3-step staircase — **5/5 cleared with 0 falls** (`max_x = 17.50 m`).
- **Unified Zero-Allocation C++17 + ONNX Runtime + ROS2 Foxy Engine (`deploy_cpp/`)**:
  - Pre-allocated tensor buffers with **`14.7 µs` (H1)** / **`21.4 µs` (Go1)** CPU ONNX inference latency (< 0.15% of 50 Hz budget).
  - Supports **Go1 (12-DOF)** and **H1 (19-DOF)** with zero C++ code changes via `--config`, plus conditional **ROS2 Foxy** `/cmd_vel` (`geometry_msgs/msg/Twist`) subscriber (`-DENABLE_ROS2=ON`).

---

## Quantitative Benchmark Results (Unified C++17 Sim2Sim Engine)

### Dual-Morphology Comparison (15 s Multi-Command + `+75 N` @ 5 s / `-90 N` @ 10 s Dual Impulse)

| Metric | Unitree Go1 (Quadruped, 12-DOF) | Unitree H1 (Humanoid, 19-DOF) |
|---|---|---|
| **Training Steps / Time (RTX 3060 6 GB)** | **140M steps / 21.1 min** (`110,747 sps`) | **100M steps / 21.6 min** (`77,123 sps`) |
| **Observation / Action Dim** | `50 -> 12` (2.5 Hz Phase-Clocked Trot) | `113 -> 19` (Incremental Delta Target) |
| **Gait Quality** | **`94.9%` Diagonal Trot (`FR↔RL=+1.00`, `0%` Pace)** | **Periodic Bipedal Gait (`z ∈ [0.95, 1.01] m`)** |
| **15 s Dual-Push Survival (`+75 N` & `-90 N`)** | **100% Survived (`t = 15.000 s`)** | **100% Survived (`t = 15.000 s`)** |
| **Push / Fall Recovery Capability** | **`±150 N` Reflex + `100%` (5/5) 4-Phase Auto Getup** | **Survives `±90 N` Walking** |
| **Complex Terrain Blind Traversal** | **5/5 Zones Cleared (0 Falls, On-Course `vx RMSE=0.134`)** | — |
| **Flat Velocity Tracking RMSE (`vx / vy / wz`)** | **`0.115 m/s` / `0.137 m/s` / `0.070 rad/s`** | **`0.303 m/s` / `0.232 m/s` / `0.569 rad/s`** |
| **C++ ONNX Runtime Latency (CPU)** | **`21.4 µs` avg / `53.6 µs` max** | **`14.7 µs` avg / `40.2 µs` max** |

### Unitree Go1 Quadruped Training & Sim2Sim Plots
![Go1 Training & C++ Sim2Sim Benchmark](docs/images/go1_sim2sim_benchmark.png)

### Unitree H1 Full-Size Bipedal Humanoid Training & Sim2Sim Plots
![H1 Training & C++ Sim2Sim Benchmark](docs/images/h1_sim2sim_benchmark.png)

---

## Project Structure

```text
unitree_rl_sim2sim/
├── training/
│   └── train_locomotion.py            # GPU PPO (Go1 PhaseTrot, FastGo1Getup, H1) + exact ONNX export
├── deploy_cpp/
│   ├── include/
│   │   ├── sim2sim_config.hpp         # YAML deploy configuration loader
│   │   ├── onnx_policy.hpp            # Low-jitter ONNX Runtime C++ wrapper
│   │   └── locomotion_controller.hpp  # Unified multi-morphology + Reflex + 4-phase Recovery FSM
│   └── src/                           # C++17 implementations + GLFW 3D viewer + ROS2 Foxy /cmd_vel
├── configs/
│   ├── go1_complex.yaml               # Go1 5-zone complex terrain + auto fall-recovery FSM
│   ├── go1_flat.yaml                  # Go1 flat terrain + auto fall-recovery FSM
│   ├── go1_getup.yaml                 # Go1 self-righting standalone config
│   └── h1_flat.yaml                   # Unitree H1 19-DOF humanoid config
├── models/
│   ├── go1_flat.onnx                  # Go1 50-dim 2.5 Hz diagonal trot policy
│   ├── go1_getup.onnx                 # Go1 42-dim fall-recovery rollover policy
│   └── h1_flat.onnx                   # H1 113-dim bipedal locomotion policy
├── assets/                            # Self-contained MuJoCo XMLs (incl. complex terrain) & STL meshes
├── scripts/
│   ├── plot_sim2sim.py                # Automated training & Sim2Sim benchmark plotting
│   └── record_demo.py                 # Headless EGL 3-scene MP4/GIF/Grid showcase recorder
└── docs/
    ├── media/                         # Recorded MP4 & GitHub README animated GIF
    ├── images/                        # Benchmark curves & 3-panel hero visual strip
    └── data/                          # Raw training & C++ Sim2Sim CSV logs
```

---

## Quick Start

### 1. Build C++17 Sim2Sim Deploy Engine (Standalone or ROS2 Foxy)
```bash
# Standalone C++17 + ONNX Runtime + MuJoCo 4.2
cmake -B build && cmake --build build -j4

# With ROS2 Foxy /cmd_vel teleop
source /opt/ros/foxy/setup.bash
cmake -B build_ros2 -DENABLE_ROS2=ON && cmake --build build_ros2 -j4
```

### 2. Run Interactive 3D Sim2Sim Demos
```bash
# [Demo 1] Unitree Go1 Complex Terrain Course + 4-Phase Auto Fall-Recovery FSM
# Controls: Hold WASD/QE (or Arrows), 1/2=Cruise, Space=+-65N, K=+-120N, F=Knockdown Flip -> Auto Getup, R=Reset
./build/sim2sim_deploy --config configs/go1_complex.yaml

# [Demo 2] Unitree Go1 Flat Terrain + Auto Fall-Recovery FSM
./build/sim2sim_deploy --config configs/go1_flat.yaml

# [Demo 3] Unitree H1 Full-Size Bipedal Humanoid (exact same C++ binary!)
./build/sim2sim_deploy --config configs/h1_flat.yaml
```

### 3. Run Headless Benchmarks, Plot Figures, or Re-Record Demo Video
```bash
./build/sim2sim_deploy --config configs/go1_flat.yaml --benchmark --csv docs/data/sim2sim_go1_flat.csv
./build/sim2sim_deploy --config configs/h1_flat.yaml --benchmark --csv docs/data/sim2sim_h1_flat.csv
conda activate unitree_rl
python scripts/plot_sim2sim.py
python scripts/record_demo.py
```
