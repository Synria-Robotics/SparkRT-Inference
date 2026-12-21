"""Standalone Pi0.5 parity runner against a real checkpoint.

Loads the Pi0.5 checkpoint via the dependency-free loader (empty-init + weight
stream + buffer materialization) and checks that the SparkRT session reproduces
``Pi05Agent._get_action_chunk`` on identical weights and identical seeded noise.
Requires a CUDA GPU (the model is ~9.3GB). Use the environment from the SparkRT installation guide.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sparkrt.io import load_policy_handle
from parity import run_parity

DEFAULT_PI05_CHECKPOINT = os.environ.get("SPARKRT_PI05_CHECKPOINT")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_PI05_CHECKPOINT,
        help="SparkMind2 Pi0.5 pretrained_model directory. "
        "Defaults to SPARKRT_PI05_CHECKPOINT when set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Pi0.5 parity requires a CUDA GPU")
    if not args.checkpoint:
        raise SystemExit(
            "provide --checkpoint or set SPARKRT_PI05_CHECKPOINT to a Pi0.5 "
            "pretrained_model directory"
        )
    if not Path(args.checkpoint).exists():
        raise SystemExit(f"checkpoint does not exist: {args.checkpoint}")

    torch.manual_seed(0)
    handle = load_policy_handle(args.checkpoint, device="cuda")

    obs = {
        "observation.images.image": torch.rand(3, 256, 256, dtype=torch.float32),
        "observation.images.image2": torch.rand(3, 256, 256, dtype=torch.float32),
        "observation.state": torch.randn(8, dtype=torch.float32),
        "task": "pick up the object and place it in the basket",
    }
    # bf16 denoising accumulates rounding; loosen tolerances vs ACT's exact match.
    run_parity(handle, obs, atol=1e-3, rtol=1e-3, backend="eager")
    run_parity(handle, obs, atol=1e-3, rtol=1e-3, backend="cudagraph")


if __name__ == "__main__":
    main()
