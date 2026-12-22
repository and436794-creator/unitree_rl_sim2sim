#!/usr/bin/env python3
"""Generate training curve & C++ ONNX/MuJoCo Sim2Sim velocity tracking + push-recovery plots."""

import argparse
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_csv(path):
    cols = {}
    with open(path, "r") as f:
        r = csv.DictReader(f)
        for k in r.fieldnames:
            cols[k] = []
        for row in r:
            for k, v in row.items():
                cols[k].append(float(v))
    return {k: np.array(v) for k, v in cols.items()}


def plot_all(train_csv: str, sim_csv: str, out_path: str, title: str):
    tr = load_csv(train_csv)
    sim = load_csv(sim_csv)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), dpi=150)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # 1. GPU PPO Training Reward Curve
    ax = axes[0, 0]
    steps_m = tr["steps"] / 1e6
    ax.plot(steps_m, tr["eval_reward"], color="#1f77b4", lw=2.2, marker="o", ms=4, label="Eval Reward")
    ax.fill_between(
        steps_m,
        tr["eval_reward"] - tr["eval_reward_std"],
        tr["eval_reward"] + tr["eval_reward_std"],
        color="#1f77b4", alpha=0.2,
    )
    ax.set_title("GPU PPO Training Curve (JAX + MuJoCo MJX on RTX 3060)")
    ax.set_xlabel("Environment Steps (Millions)")
    ax.set_ylabel("Episode Reward")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. C++ Sim2Sim Longitudinal Velocity Tracking under Push Impulses
    ax = axes[0, 1]
    ax.axvspan(5.0, 5.2, color="#ffcccc", alpha=0.7, label="+75 N Lateral Impulse")
    ax.axvspan(10.0, 10.2, color="#ffd9b3", alpha=0.7, label="-90 N Lateral Impulse")
    ax.plot(sim["time"], sim["cmd_vx"], "k--", lw=1.8, label="Cmd vx")
    ax.plot(sim["time"], sim["vx"], color="#1f77b4", lw=1.8, label="Actual vx (C++ ONNX)")
    ax.set_title("C++ Sim2Sim Forward Velocity Tracking (vx)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Linear Velocity vx (m/s)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # 3. Lateral Velocity & Yaw Rate Recovery under Impulses
    ax = axes[1, 0]
    ax.axvspan(5.0, 5.2, color="#ffcccc", alpha=0.7)
    ax.axvspan(10.0, 10.2, color="#ffd9b3", alpha=0.7)
    ax.plot(sim["time"], sim["cmd_vy"], "k--", lw=1.4, label="Cmd vy")
    ax.plot(sim["time"], sim["vy"], color="#2ca02c", lw=1.8, label="Actual vy")
    ax.plot(sim["time"], sim["cmd_wz"], color="#9467bd", ls=":", lw=1.4, label="Cmd wz")
    ax.plot(sim["time"], sim["wz"], color="#ff7f0e", lw=1.5, label="Actual wz")
    ax.set_title("Lateral Disturbance Rejection (vy & Yaw Rate wz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (m/s, rad/s)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, ncol=2)

    # 4. Base Height Stability & C++ ONNX Runtime Inference Latency
    ax = axes[1, 1]
    ax.axvspan(5.0, 5.2, color="#ffcccc", alpha=0.7)
    ax.axvspan(10.0, 10.2, color="#ffd9b3", alpha=0.7)
    l1 = ax.plot(sim["time"], sim["height"], color="#1f77b4", lw=2.0, label="Base Height z (m)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Base Height z (m)", color="#1f77b4")
    ax.set_ylim(0.0, max(0.5, float(np.max(sim["height"])) * 1.35))
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    l2 = ax2.plot(sim["time"], sim["infer_us"], color="#d62728", alpha=0.65, lw=1.2, label="ONNX Infer Latency (us)")
    ax2.set_ylabel("ONNX Inference Latency (us)", color="#d62728")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.5, loc="lower right")
    ax.set_title("Base Height Stability & Real-Time C++ ONNX Latency")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", default="docs/data/train_go1_flat.csv")
    p.add_argument("--sim-csv", default="docs/data/sim2sim_go1_flat.csv")
    p.add_argument("--out", default="docs/images/go1_sim2sim_benchmark.png")
    p.add_argument("--title", default="Unitree Go1 RL Locomotion: GPU Training & C++ ONNX/MuJoCo Sim2Sim")
    args = p.parse_args()
    plot_all(args.train_csv, args.sim_csv, args.out, args.title)
