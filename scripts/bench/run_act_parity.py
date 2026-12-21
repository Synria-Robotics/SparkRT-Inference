"""Standalone ACT parity runner against a real checkpoint.

Loads the ACT checkpoint via the dependency-free loader and checks that the
SparkRT session reproduces ``ACTAgent.predict_action_chunk`` on identical
weights. Use the environment from the SparkRT installation guide.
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

DEFAULT_ACT_CHECKPOINT = os.environ.get("SPARKRT_ACT_CHECKPOINT")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_ACT_CHECKPOINT,
        help="SparkMind2 ACT pretrained_model directory. "
        "Defaults to SPARKRT_ACT_CHECKPOINT when set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint:
        raise SystemExit(
            "provide --checkpoint or set SPARKRT_ACT_CHECKPOINT to an ACT "
            "pretrained_model directory"
        )
    if not Path(args.checkpoint).exists():
        raise SystemExit(f"checkpoint does not exist: {args.checkpoint}")

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    handle = load_policy_handle(args.checkpoint, device=device)

    obs = {
        "observation.images.top": torch.rand(3, 480, 640, dtype=torch.float32),
        "observation.state": torch.randn(14, dtype=torch.float32),
    }
    run_parity(handle, obs, atol=1e-4, rtol=1e-4, backend="eager")
    if device == "cuda":
        # ACT forward is captured as a single graph on CUDA.
        run_parity(handle, obs, atol=1e-4, rtol=1e-4, backend="cudagraph")


if __name__ == "__main__":
    main()
