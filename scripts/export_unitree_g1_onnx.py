#!/usr/bin/env python3
"""Export Unitree RL TorchScript policy (.pt) to standard ONNX (.onnx) for C++ ONNX Runtime deployment."""

import argparse
import os
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pt",
        default="third_party/unitree_rl_gym/deploy/pre_train/g1/motion.pt",
        help="Path to TorchScript .pt policy",
    )
    parser.add_argument(
        "--out",
        default="models/g1_policy.onnx",
        help="Output ONNX file path",
    )
    parser.add_argument("--num-obs", type=int, default=47)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    policy = torch.jit.load(args.pt, map_location="cpu")
    policy.eval()

    dummy_obs = torch.zeros(1, args.num_obs, dtype=torch.float32)
    with torch.no_grad():
        out_pt = policy(dummy_obs)

    torch.onnx.export(
        policy,
        dummy_obs,
        args.out,
        input_names=["obs"],
        output_names=["action"],
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported {args.pt} -> {args.out} | input={tuple(dummy_obs.shape)} output={tuple(out_pt.shape)}")


if __name__ == "__main__":
    main()
